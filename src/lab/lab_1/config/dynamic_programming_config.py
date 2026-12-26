from dataclasses import asdict, dataclass
import hashlib
import json


@dataclass(frozen=True)
class DPConfig:
    """Cấu hình bất biến cho sampling, kiểm chứng empirical model và hai solver Value Iteration/Policy Iteration.

    Args:
        gamma: float = 0.99 — hệ số chiết khấu trong Bellman backup.
        vi_tolerance: float = 1e-6 — ngưỡng dừng sweep của Value Iteration.
        pi_evaluation_tolerance: float = 1e-8 — ngưỡng dừng iterative policy evaluation.
        optimality_residual_tolerance: float = 1e-6 — ngưỡng xác nhận hội tụ cuối.
        vi_max_sweeps: int = 5000 — số sweep tối đa của Value Iteration.
        pi_max_outer_iterations: int = 100 — số vòng cải tiến policy tối đa của Policy Iteration.
        pi_max_inner_sweeps: int = 5000 — số sweep tối đa mỗi lần đánh giá policy.
        sampling_checkpoints: tuple[int, ...] = (10_000, 50_000, 100_000) — các mốc báo coverage.
        sampling_hard_cap: int = 200_000 — số transition tối đa được thu.
        validation_budget: int = 10_000 — ngân sách mẫu held-out.
        planning_wall_time_cap_seconds: float = 120.0 — giới hạn thời gian mỗi solver.
        sampling_seed_stream_name: str = "sampling" — tên stream seed cho collection.
        validation_seed_stream_name: str = "validation" — tên stream seed cho held-out.
        tie_break: str = "lowest_valid_action_index" — quy tắc chọn action khi Q bằng nhau.
        unknown_action_strategy: str = "mask" — loại action chưa thăm khỏi maximization.
        unknown_state_strategy: str = "fixed_zero_planning_boundary" — V(s)=0 ở state không hỗ trợ.
        terminal_strategy: str = "separate_absorbing_sentinel" — sentinel N riêng, V(N)=0.

    Workflow:
        1. Lưu toàn bộ tham số làm field của frozen dataclass để mọi artifact dùng cùng một bản config.
        2. Kiểm tra gamma nằm trong [0, 1); nếu không, raise ValueError.
        3. Kiểm tra ba tolerance đều dương; kiểm tra năm budget (vi_max_sweeps,
           pi_max_outer_iterations, pi_max_inner_sweeps, sampling_hard_cap,
           validation_budget) đều là int dương; sai thì raise ValueError.
        4. Kiểm tra sampling_checkpoints không rỗng, tăng nghiêm ngặt và checkpoint
           lớn nhất không vượt sampling_hard_cap; kiểm tra wall-time cap dương.
        5. Kiểm tra sáu chuỗi chiến lược/stream đều là str không rỗng, tránh
           tên stream rỗng làm trùng seed giữa sampling và validation.
        6. Hàm fingerprint() serialize toàn bộ field bằng asdict với sort_keys,
           băm SHA-256 để gắn vào SamplingResult và DPResult phục vụ truy vết.

    Returns:
        DPConfig — instance đã validate; gọi fingerprint() trả về str (hex SHA-256)
            làm định danh cấu hình cho mọi kết quả downstream.
    """
    gamma: float = 0.99
    vi_tolerance: float = 1e-6
    pi_evaluation_tolerance: float = 1e-8
    optimality_residual_tolerance: float = 1e-6
    vi_max_sweeps: int = 5000
    pi_max_outer_iterations: int = 100
    pi_max_inner_sweeps: int = 5000
    sampling_checkpoints: tuple[int, ...] = (10_000, 50_000, 100_000)
    sampling_hard_cap: int = 200_000
    validation_budget: int = 10_000
    planning_wall_time_cap_seconds: float = 120.0
    sampling_seed_stream_name: str = "sampling"
    validation_seed_stream_name: str = "validation"
    tie_break: str = "lowest_valid_action_index"
    unknown_action_strategy: str = "mask"
    unknown_state_strategy: str = "fixed_zero_planning_boundary"
    terminal_strategy: str = "separate_absorbing_sentinel"

    def __post_init__(self) -> None:
        if not (0.0 <= self.gamma < 1.0):
            raise ValueError("gamma must be in [0.0, 1.0)")
        for name, value in (
            ("vi_tolerance", self.vi_tolerance),
            ("pi_evaluation_tolerance", self.pi_evaluation_tolerance),
            ("optimality_residual_tolerance", self.optimality_residual_tolerance),
        ):
            if not value > 0.0:
                raise ValueError(f"{name} must be positive")
        for name, value in (
            ("vi_max_sweeps", self.vi_max_sweeps),
            ("pi_max_outer_iterations", self.pi_max_outer_iterations),
            ("pi_max_inner_sweeps", self.pi_max_inner_sweeps),
            ("sampling_hard_cap", self.sampling_hard_cap),
            ("validation_budget", self.validation_budget),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not self.sampling_checkpoints:
            raise ValueError("sampling_checkpoints must not be empty")
        previous = 0
        for checkpoint in self.sampling_checkpoints:
            if type(checkpoint) is not int or checkpoint <= previous:
                raise ValueError("sampling_checkpoints must be strictly increasing positive integers")
            previous = checkpoint
        if self.sampling_checkpoints[-1] > self.sampling_hard_cap:
            raise ValueError("sampling_checkpoints must not exceed sampling_hard_cap")
        if not self.planning_wall_time_cap_seconds > 0.0:
            raise ValueError("planning_wall_time_cap_seconds must be positive")
        for name, value in (
            ("sampling_seed_stream_name", self.sampling_seed_stream_name),
            ("validation_seed_stream_name", self.validation_seed_stream_name),
            ("tie_break", self.tie_break),
            ("unknown_action_strategy", self.unknown_action_strategy),
            ("unknown_state_strategy", self.unknown_state_strategy),
            ("terminal_strategy", self.terminal_strategy),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string")

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
