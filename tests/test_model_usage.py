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


def test_a_model_is_kept_until_the_idle_time_has_fully_passed() -> None:
    usage = ModelUsage()
    usage.mark("Umum", now=0.0)
    assert usage.idle("CIFAR-10", now=IDLE_SECONDS - 0.001) == []
    assert usage.idle("CIFAR-10", now=IDLE_SECONDS) == ["Umum"]


def test_using_a_model_again_restarts_its_idle_time() -> None:
    usage = ModelUsage()
    usage.mark("Umum", now=0.0)
    usage.mark("Umum", now=IDLE_SECONDS - 1)
    assert usage.idle("CIFAR-10", now=IDLE_SECONDS) == []


def test_an_explicit_idle_time_overrides_the_default() -> None:
    usage = ModelUsage()
    usage.mark("Umum", now=0.0)
    assert usage.idle("CIFAR-10", now=5.0, idle_seconds=5.0) == ["Umum"]


def test_a_released_model_is_tracked_again_once_used() -> None:
    usage = ModelUsage()
    usage.mark("Umum", now=0.0)
    assert usage.idle("CIFAR-10", now=IDLE_SECONDS) == ["Umum"]
    usage.mark("Umum", now=IDLE_SECONDS + 1)
    assert usage.idle("CIFAR-10", now=2 * IDLE_SECONDS + 1) == ["Umum"]


def test_marks_from_many_sessions_at_once_are_all_kept() -> None:
    import threading

    # Every visitor's script run marks the model from its own thread.
    usage = ModelUsage()
    kinds = [f"model-{index}" for index in range(50)]
    threads = [threading.Thread(target=usage.mark, args=(kind, 0.0)) for kind in kinds]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(usage.idle("aktif", now=IDLE_SECONDS)) == sorted(kinds)
