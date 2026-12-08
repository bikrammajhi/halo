#!/usr/bin/env python
"""The SFT script's data-option refusals: each fires on its own condition, and the default run passes them all."""

import re
from types import SimpleNamespace

import pytest

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.sft import SFTScriptArguments
from halo.trainers.sft_rules import (
    SFT_EP_THROUGHPUT_ENV,
    apply_sft_ep_throughput_mode,
    reject_unsupported_sft_data_options,
    reject_unsupported_tree_packing,
    reject_unsupported_vlm_sft_options,
)


def _data_options(**overrides) -> SimpleNamespace:
    return SimpleNamespace(
        **{"packing": False, "padding_free": False, "max_length": 1024, "eval_packing": None, **overrides}
    )


def _parallelism(**overrides) -> SimpleNamespace:
    return SimpleNamespace(**{"context_parallel_size": 1, "pipeline_parallel_size": 1, **overrides})


def test_the_default_run_passes_every_data_option_refusal():
    reject_unsupported_sft_data_options(_data_options(), ParallelismArguments())
    reject_unsupported_sft_data_options(_data_options(packing=True, eval_packing=False), _parallelism())
    reject_unsupported_vlm_sft_options(SFTScriptArguments(), _data_options(), preprocessed=False)


@pytest.mark.parametrize(
    ("options", "parallelism", "opening"),
    [
        ({"padding_free": True}, {"context_parallel_size": 2}, "Context Parallelism (CP) is NOT compatible with"),
        ({"padding_free": True}, {"pipeline_parallel_size": 2}, "Pipeline Parallelism (PP) is NOT compatible with"),
        ({"packing": True, "padding_free": True}, {}, "Cannot use both 'packing' and 'padding_free' simultaneously."),
        ({"packing": True, "max_length": None}, {}, "packing=True requires an explicit max_length"),
        ({"packing": True, "max_length": 0}, {}, "packing=True requires an explicit max_length"),
        ({"eval_packing": True}, {}, "eval_packing=True packs nothing without packing=True"),
    ],
    ids=["cp", "pp", "packing", "null-length", "zero-length", "eval-packing"],
)
def test_each_data_option_conflict_raises_its_message(options, parallelism, opening):
    with pytest.raises(ValueError, match="^" + re.escape(opening)):
        reject_unsupported_sft_data_options(_data_options(**options), _parallelism(**parallelism))


def _ep_throughput_run() -> dict[str, SimpleNamespace]:
    return {
        "args": SimpleNamespace(gradient_checkpointing_plan="off"),
        "sft_config": SimpleNamespace(
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": True},
            activation_checkpointing=True,
            activation_checkpointing_kwargs={"use_reentrant": True},
            use_liger_kernel=True,
            liger_kernel_config={"rms_norm": True},
            max_length=2048,
            per_device_train_batch_size=1,
        ),
        "model_config": SimpleNamespace(use_peft=False),
        "dist_args": SimpleNamespace(
            expert_parallel_size=8,
            fsdp_shard_ep1_experts=True,
            context_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
        ),
    }


def test_ep_throughput_mode_is_opt_in_and_preserves_other_liger_kernels(monkeypatch):
    run = _ep_throughput_run()
    monkeypatch.delenv(SFT_EP_THROUGHPUT_ENV, raising=False)
    assert not apply_sft_ep_throughput_mode(**run)
    assert run["sft_config"].gradient_checkpointing

    monkeypatch.setenv(SFT_EP_THROUGHPUT_ENV, "1")
    assert apply_sft_ep_throughput_mode(**run)
    assert not run["sft_config"].gradient_checkpointing
    assert run["sft_config"].gradient_checkpointing_kwargs is None
    assert not run["sft_config"].activation_checkpointing
    assert run["sft_config"].activation_checkpointing_kwargs is None
    assert run["sft_config"].liger_kernel_config == {
        "rms_norm": True,
        "cross_entropy": False,
        "fused_linear_cross_entropy": True,
    }


def test_ep_throughput_mode_retains_checkpointing_above_the_token_budget(monkeypatch):
    run = _ep_throughput_run()
    run["sft_config"].max_length = 32768
    monkeypatch.setenv(SFT_EP_THROUGHPUT_ENV, "1")
    assert apply_sft_ep_throughput_mode(**run)
    assert run["sft_config"].gradient_checkpointing
    assert run["sft_config"].activation_checkpointing
    assert run["sft_config"].gradient_checkpointing_kwargs == {"use_reentrant": True, "every_n_layers": 2}
    assert run["sft_config"].activation_checkpointing_kwargs == {"use_reentrant": True, "every_n_layers": 2}
    assert not run["dist_args"].fsdp_reshard_after_forward
    assert run["sft_config"].liger_kernel_config["fused_linear_cross_entropy"]


def test_ep1_full_shards_and_disables_checkpointing_at_the_partial_budget(monkeypatch):
    run = _ep_throughput_run()
    run["dist_args"].expert_parallel_size = 1
    run["sft_config"].max_length = 32768
    monkeypatch.setenv(SFT_EP_THROUGHPUT_ENV, "1")
    assert apply_sft_ep_throughput_mode(**run)
    assert run["dist_args"].fsdp_reshard_after_forward
    assert not run["sft_config"].gradient_checkpointing
    assert run["sft_config"].gradient_checkpointing_kwargs is None
    assert not run["sft_config"].activation_checkpointing
    assert run["sft_config"].activation_checkpointing_kwargs is None


def test_ep1_with_fsdp_sharded_experts_uses_the_throughput_mode(monkeypatch):
    run = _ep_throughput_run()
    run["dist_args"].expert_parallel_size = 1
    monkeypatch.setenv(SFT_EP_THROUGHPUT_ENV, "1")
    assert apply_sft_ep_throughput_mode(**run)
    assert not run["sft_config"].gradient_checkpointing
    assert run["sft_config"].liger_kernel_config["fused_linear_cross_entropy"]


def test_ep1_without_fsdp_sharded_experts_is_refused(monkeypatch):
    run = _ep_throughput_run()
    run["dist_args"].expert_parallel_size = 1
    run["dist_args"].fsdp_shard_ep1_experts = False
    monkeypatch.setenv(SFT_EP_THROUGHPUT_ENV, "1")
    with pytest.raises(ValueError, match="expert_parallel_size > 1 or fsdp_shard_ep1_experts"):
        apply_sft_ep_throughput_mode(**run)


def test_ep1_full_shards_to_retain_partial_checkpointing_above_the_partial_budget(monkeypatch):
    run = _ep_throughput_run()
    run["dist_args"].expert_parallel_size = 1
    run["sft_config"].max_length = 65536
    monkeypatch.setenv(SFT_EP_THROUGHPUT_ENV, "1")
    assert apply_sft_ep_throughput_mode(**run)
    assert run["dist_args"].fsdp_reshard_after_forward
    assert run["sft_config"].gradient_checkpointing
    assert run["sft_config"].activation_checkpointing
    assert run["sft_config"].gradient_checkpointing_kwargs == {"use_reentrant": True, "every_n_layers": 2}
    assert run["sft_config"].activation_checkpointing_kwargs == {"use_reentrant": True, "every_n_layers": 2}


def test_ep_above_one_fully_checkpoints_above_the_partial_budget_without_full_shard(monkeypatch):
    run = _ep_throughput_run()
    run["sft_config"].max_length = 65536
    monkeypatch.setenv(SFT_EP_THROUGHPUT_ENV, "1")
    assert apply_sft_ep_throughput_mode(**run)
    assert not run["dist_args"].fsdp_reshard_after_forward
    assert run["sft_config"].gradient_checkpointing
    assert run["sft_config"].activation_checkpointing
    assert run["sft_config"].gradient_checkpointing_kwargs == {"use_reentrant": True, "every_n_layers": 1}
    assert run["sft_config"].activation_checkpointing_kwargs == {"use_reentrant": True, "every_n_layers": 1}


@pytest.mark.parametrize(
    ("holder", "field", "value"),
    [
        ("dist_args", "context_parallel_size", 2),
        ("dist_args", "tensor_parallel_size", 2),
        ("dist_args", "pipeline_parallel_size", 2),
        ("model_config", "use_peft", True),
        ("sft_config", "use_liger_kernel", False),
        ("sft_config", "max_length", None),
        ("args", "gradient_checkpointing_plan", "auto"),
    ],
)
def test_ep_throughput_mode_refuses_unsupported_layouts(monkeypatch, holder, field, value):
    run = _ep_throughput_run()
    monkeypatch.setenv(SFT_EP_THROUGHPUT_ENV, "1")
    setattr(run[holder], field, value)
    with pytest.raises(ValueError, match=f"^{SFT_EP_THROUGHPUT_ENV}=1 needs:"):
        apply_sft_ep_throughput_mode(**run)


def _tree_run() -> dict[str, SimpleNamespace]:
    """The arguments of a run tree packing supports, by parameter of the refusal."""
    return {
        "args": SimpleNamespace(
            tree_share_markers=["\nQuestion:\n"], train_on_completions_only=True, train_sinks=False
        ),
        "sft_config": SimpleNamespace(packing=True, packing_strategy="bfd", eval_packing=None, torch_compile=False),
        "dist_args": SimpleNamespace(context_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=1),
    }


@pytest.mark.parametrize(
    ("holder", "field", "value", "match"),
    [
        ("args", "tree_share_markers", [], "tree_share_markers"),
        ("sft_config", "packing", False, "packing: true"),
        ("sft_config", "packing_strategy", "wrapped", "packing_strategy: bfd"),
        ("sft_config", "eval_packing", False, "eval_packing left on"),
        ("args", "train_on_completions_only", False, "train_on_completions_only: true"),
        ("dist_args", "context_parallel_size", 2, "no context or pipeline parallelism"),
        ("dist_args", "pipeline_parallel_size", 2, "no context or pipeline parallelism"),
        ("dist_args", "tensor_parallel_size", 2, "no tensor parallelism"),
        ("sft_config", "torch_compile", True, "torch_compile off"),
        ("args", "train_sinks", True, "train_sinks off"),
    ],
)
def test_tree_packing_refuses_every_option_that_would_reshape_a_tree_row(holder, field, value, match):
    run = _tree_run()
    reject_unsupported_tree_packing(**run)
    setattr(run[holder], field, value)
    with pytest.raises(ValueError, match=f"^tree_packing needs: {match}") as refusal:
        reject_unsupported_tree_packing(**run)
    assert str(refusal.value).count(";") == 0, "only the option that was changed is named"


@pytest.mark.parametrize(
    ("options", "args", "opening"),
    [
        ({"packing": True}, {}, "packing / padding_free are not supported for VLM training"),
        ({"padding_free": True}, {}, "packing / padding_free are not supported for VLM training"),
        (
            {},
            {"train_on_last_assistant_only": True},
            "train_on_last_assistant_only is not implemented on the VLM path",
        ),
    ],
    ids=["packing", "padding-free", "last-assistant-only"],
)
def test_the_raw_vlm_path_refuses_what_it_does_not_implement(options, args, opening):
    with pytest.raises(ValueError, match="^" + re.escape(opening)):
        reject_unsupported_vlm_sft_options(SFTScriptArguments(**args), _data_options(**options), preprocessed=False)


def test_a_preprocessed_vlm_dataset_trains_as_baked():
    """Its packing was decided by the bake, so only tree packing, which no VLM row can take, is refused."""
    baked = SFTScriptArguments(train_on_last_assistant_only=True)
    reject_unsupported_vlm_sft_options(baked, _data_options(packing=True), preprocessed=True)
    with pytest.raises(ValueError, match="Halo SFT on the VLM path .*tree_packing"):
        reject_unsupported_vlm_sft_options(SFTScriptArguments(tree_packing=True), _data_options(), preprocessed=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
