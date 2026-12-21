from __future__ import annotations

from model_usage import IDLE_SECONDS, ModelUsage


def test_a_model_another_visitor_used_just_now_is_kept() -> None:
    usage = ModelUsage()
    usage.mark("Umum", now=100.0)
    usage.mark("CIFAR-10", now=110.0)
    assert usage.idle("CIFAR-10", now=110.0) == []


def test_a_model_nobody_used_for_a_while_is_released_once() -> None:
    usage = ModelUsage()
    usage.mark("Umum", now=0.0)
    usage.mark("CIFAR-10", now=IDLE_SECONDS)
    assert usage.idle("CIFAR-10", now=IDLE_SECONDS) == ["Umum"]
    assert usage.idle("CIFAR-10", now=IDLE_SECONDS + 1) == []


def test_the_active_model_is_never_released() -> None:
    usage = ModelUsage()
    usage.mark("CIFAR-10", now=0.0)
    assert usage.idle("CIFAR-10", now=10 * IDLE_SECONDS) == []
