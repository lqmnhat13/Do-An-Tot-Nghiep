import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional, Dict, Set

from src.contracts.audio import AudioTask, AudioPriority
from src.audio.tts_engine import TTSEngine


@dataclass(eq=False)
class _QueuedAudio:
    task: AudioTask
    generation: int
    safety_generation: int

    def __lt__(self, other: "_QueuedAudio") -> bool:
        return self.task < other.task


class AudioCoordinator:
    """Single audio owner with priority, expiry and atomic cancellation/mode gating."""

    def __init__(self, tts_engine: Optional[TTSEngine] = None, dedup_window_sec: float = 1.5):
        self.tts_engine = tts_engine or TTSEngine()
        self.dedup_window_sec = dedup_window_sec
        self._queue: queue.PriorityQueue[_QueuedAudio] = queue.PriorityQueue()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._current_task: Optional[AudioTask] = None
        self._current_entry: Optional[_QueuedAudio] = None
        self._current_lock = threading.Lock()
        self._generation = 0
        self._safety_generation = 0
        self._safety_alerts_enabled = True
        self._recent_texts: Dict[str, float] = {}
        self._dropped_expired_count = 0
        self._interrupted_count = 0
        self._pending_tasks_count = 0

    def start(self) -> None:
        with self._current_lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._audio_loop, name="AudioCoordinatorWorker", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._current_lock:
            self._running = False
            self._interrupt_locked()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.tts_engine.close()

    def set_safety_alerts_enabled(self, enabled: bool) -> None:
        """Gate HIGH_RISK; disabling also invalidates previously dequeued safety tasks."""
        with self._current_lock:
            self._safety_alerts_enabled = enabled
            if enabled:
                return
            self._safety_generation += 1
            if self._current_task and self._current_task.priority == AudioPriority.HIGH_RISK:
                self.tts_engine.stop()
                self._current_task = None
                self._current_entry = None
                self._interrupted_count += 1
            retained = []
            while True:
                try:
                    entry = self._queue.get_nowait()
                except queue.Empty:
                    break
                if entry.task.priority == AudioPriority.HIGH_RISK:
                    self._pending_tasks_count = max(0, self._pending_tasks_count - 1)
                else:
                    retained.append(entry)
            for entry in retained:
                self._queue.put(entry)

    def retain_safety_alerts(self, supported_keys: Set[str]) -> bool:
        """Dừng câu cảnh báo đang đọc và bỏ câu đang chờ có alert_key không còn trong supported_keys.

        Người dùng đi qua vật thì câu về vật đó không còn đúng: đọc tiếp chỉ làm trễ cảnh báo sau.
        Trả về True nếu có câu bị huỷ.
        """
        def stale(task: AudioTask) -> bool:
            return (task.priority == AudioPriority.HIGH_RISK and task.alert_key is not None
                    and task.alert_key not in supported_keys)

        with self._current_lock:
            revoked = False
            if self._current_task is not None and stale(self._current_task):
                self.tts_engine.stop()
                self._current_task = None
                self._current_entry = None
                self._interrupted_count += 1
                revoked = True
            retained = []
            while True:
                try:
                    entry = self._queue.get_nowait()
                except queue.Empty:
                    break
                if stale(entry.task):
                    self._pending_tasks_count = max(0, self._pending_tasks_count - 1)
                    revoked = True
                else:
                    retained.append(entry)
            for entry in retained:
                self._queue.put(entry)
            return revoked

    def play_earcon(self, sound_file: str) -> bool:
        """Âm báo song song, không qua hàng đợi: không ngắt và không chờ câu đang đọc.

        Giữ _current_lock như mọi lần bắt đầu phát khác, để không mở output stream hai lần cùng lúc.
        """
        with self._current_lock:
            if not self._running:
                return False
            play = getattr(self.tts_engine, "play_earcon", None)
            return bool(play(sound_file)) if callable(play) else False

    def is_pending_or_playing(self, task: AudioTask) -> bool:
        """Task này còn trong hàng chờ hoặc đang phát."""
        with self._current_lock:
            if self._current_task is task:
                return True
            with self._queue.mutex:
                return any(entry.task is task for entry in self._queue.queue)

    def post_task(self, task: AudioTask) -> bool:
        with self._current_lock:
            if task.priority == AudioPriority.HIGH_RISK and not self._safety_alerts_enabled:
                return False
            now = time.monotonic()
            if task.is_expired(now):
                self._dropped_expired_count += 1
                return False
            last_time = self._recent_texts.get(task.text, 0.0)
            if now - last_time < self.dedup_window_sec and task.priority != AudioPriority.HIGH_RISK:
                return False
            self._recent_texts[task.text] = now
            if (self._current_task is not None
                    and task.priority < self._current_task.priority
                    and self._current_task.interruptible):
                self.tts_engine.stop()
                self._interrupted_count += 1
                self._current_task = None
                self._current_entry = None
            self._pending_tasks_count += 1
            self._queue.put(_QueuedAudio(task, self._generation, self._safety_generation))
            return True

    def _interrupt_locked(self) -> None:
        self._generation += 1
        self.tts_engine.stop()
        self._current_task = None
        self._current_entry = None
        self._pending_tasks_count = 0
        self._recent_texts.clear()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def interrupt(self) -> None:
        """Stop playback and invalidate queued AND dequeued tasks atomically."""
        with self._current_lock:
            self._interrupt_locked()

    @property
    def is_speaking(self) -> bool:
        with self._current_lock:
            return self.tts_engine.is_speaking()

    @property
    def is_busy(self) -> bool:
        with self._current_lock:
            return (self._current_task is not None or self._pending_tasks_count > 0
                    or not self._queue.empty() or self.tts_engine.is_speaking())

    def wait_until_idle(self, timeout: Optional[float] = None) -> bool:
        t_start = time.monotonic()
        while self.is_busy:
            if timeout is not None and time.monotonic() - t_start >= timeout:
                return False
            time.sleep(0.02)
        return True

    @property
    def dropped_expired_count(self) -> int:
        with self._current_lock:
            return self._dropped_expired_count

    @property
    def interrupted_count(self) -> int:
        with self._current_lock:
            return self._interrupted_count

    def _eligible_locked(self, entry: _QueuedAudio, check_expiry: bool = True) -> bool:
        if not self._running or entry.generation != self._generation:
            return False
        if entry.task.priority == AudioPriority.HIGH_RISK:
            if not self._safety_alerts_enabled or entry.safety_generation != self._safety_generation:
                return False
        if check_expiry and entry.task.is_expired(time.monotonic()):
            self._dropped_expired_count += 1
            return False
        return True

    def _play_entry(self, entry: _QueuedAudio) -> None:
        """All playback starts hold the same lock as mode changes; waits never do."""
        task = entry.task
        with self._current_lock:
            if not self._eligible_locked(entry):
                return
            self._current_entry = entry
            self._current_task = task
            if task.sound_file:
                self.tts_engine.play_sound(task.sound_file)
        if task.sound_file:
            self.tts_engine.wait_until_done(timeout=0.5)
        with self._current_lock:
            # Chuông và câu là một cảnh báo: hạn đã xét trước chuông. Xét lại ở đây thì dữ liệu
            # nguồn cũ ~0,9 s (độ sâu đầu tiên lúc mở app) làm câu hết hạn trong lúc chuông kêu,
            # người dùng chỉ nghe chuông. Huỷ vì vật hết nguy hiểm / đổi chế độ / C, S vẫn có hiệu lực.
            if (self._current_entry is not entry
                    or not self._eligible_locked(entry, check_expiry=not task.sound_file)):
                return
            if task.text:
                self.tts_engine.speak(task.text)
        while True:
            with self._current_lock:
                if (not self._running or self._current_entry is not entry
                        or not self.tts_engine.is_speaking()):
                    return
            time.sleep(0.02)

    def _audio_loop(self) -> None:
        while self._running:
            try:
                entry = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._play_entry(entry)
            finally:
                with self._current_lock:
                    if self._current_entry is entry:
                        self._current_task = None
                        self._current_entry = None
                    # A cancelled generation must not decrement counts for new tasks.
                    if entry.generation == self._generation:
                        self._pending_tasks_count = max(0, self._pending_tasks_count - 1)
