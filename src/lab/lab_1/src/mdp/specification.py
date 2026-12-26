from dataclasses import dataclass

from ..contracts import EnvironmentInfo


@dataclass(frozen=True)
class StateComponentSpec:
    """Đặc tả bất biến cho một biến thành phần trong vector trạng thái MDP.

    Args:
        name: str — tên biến trạng thái trong observation space.
        meaning: str — ý nghĩa vật lý của biến trạng thái.
        unit: str — đơn vị đo tương ứng.
        low: float — cận dưới hợp lệ của biến theo môi trường.
        high: float — cận trên hợp lệ của biến theo môi trường.

    Workflow:
        1. Lưu thông tin mô tả và biên vật lý của một chiều trạng thái dưới dạng frozen dataclass.

    Returns:
        StateComponentSpec — bản ghi đặc tả cho một chiều của state space.
    """
    name: str
    meaning: str
    unit: str
    low: float
    high: float


@dataclass(frozen=True)
class MDPSpecification:
    """Đặc tả bài toán điều khiển dưới dạng Markov Decision Process (S, A, P, R, gamma).

    Args:
        env_id: str — mã định danh môi trường Gymnasium (ví dụ "CartPole-v1").
        state_components: tuple[StateComponentSpec, ...] — danh sách đặc tả các chiều state.
        state_space_is_continuous: bool — cờ cho biết state space gốc là liên tục.
        action_space_values: tuple[int, ...] — tập các chỉ số hành động rời rạc hợp lệ.
        action_descriptions: tuple[str, ...] — mô tả ý nghĩa từng hành động.
        transition_model_note: str — ghi chú bản chất mô hình chuyển trạng thái P(s'|s,a).
        reward_rule: str — quy tắc tính phần thưởng mỗi bước.
        termination_rule: str — điều kiện kết thúc tự nhiên (terminated).
        truncation_rule: str — điều kiện cắt ngang theo giới hạn bước (truncated).
        planning_gamma: float — hệ số chiết khấu gamma dùng trong pha planning.
        planning_objective: str — mục tiêu tối ưu hóa khi chạy DP.
        evaluation_objective: str — mục tiêu đánh giá rollout trên môi trường thật.

    Workflow:
        1. Tập hợp đầy đủ các thành phần MDP vào một bản ghi bất biến để dùng cho báo cáo và kiểm chứng.

    Returns:
        MDPSpecification — đặc tả MDP hoàn chỉnh cho môi trường.
    """
    env_id: str
    state_components: tuple[StateComponentSpec, ...]
    state_space_is_continuous: bool
    action_space_values: tuple[int, ...]
    action_descriptions: tuple[str, ...]
    transition_model_note: str
    reward_rule: str
    termination_rule: str
    truncation_rule: str
    planning_gamma: float
    planning_objective: str
    evaluation_objective: str


def describe_cartpole_mdp(info: EnvironmentInfo, gamma: float) -> MDPSpecification:
    """Xây dựng đặc tả MDP cho môi trường CartPole-v1 từ thông tin kiểm tra môi trường.

    Args:
        info: EnvironmentInfo — metadata trích xuất từ môi trường CartPole-v1 (shape, biên,
            tên biến, đơn vị, tập action, quy tắc reward và điều kiện dừng).
        gamma: float — hệ số chiết khấu nằm trong nửa khoảng [0.0, 1.0).

    Workflow:
        1. Kiểm tra gamma nằm trong [0.0, 1.0); nếu sai thì raise ValueError.
        2. Kiểm tra observation_shape là vector 4 chiều đúng chuẩn CartPole; sai thì raise ValueError.
        3. Ánh xạ 4 chiều observation thành tuple các StateComponentSpec kèm tên, ý nghĩa,
           đơn vị và cận [low, high].
        4. Đóng gói tập action, ghi chú transition model thực nghiệm, quy tắc reward/dừng
           và mục tiêu planning/evaluation vào MDPSpecification.

    Returns:
        MDPSpecification — bản mô tả đầy đủ CartPole-v1 dưới dạng MDP.
    """
    if not (0.0 <= gamma < 1.0):
        raise ValueError("gamma must be in [0.0, 1.0)")
    if len(info.observation_shape) != 1 or info.observation_shape[0] != 4:
        raise ValueError("Expected 4-dimensional CartPole observation space")

    meanings = (
        "Cart position",
        "Cart velocity",
        "Pole angle",
        "Pole angular velocity",
    )
    components = tuple(
        StateComponentSpec(
            name=str(info.observation_names[i]),
            meaning=meanings[i],
            unit=str(info.observation_units[i]),
            low=float(info.observation_low[i]),
            high=float(info.observation_high[i]),
        )
        for i in range(4)
    )

    return MDPSpecification(
        env_id=info.env_id,
        state_components=components,
        state_space_is_continuous=True,
        action_space_values=tuple(range(info.action_count)),
        action_descriptions=info.action_descriptions,
        transition_model_note="Simulator dynamics; estimated empirically from samples rather than extracted from internal equations",
        reward_rule=info.reward_rule,
        termination_rule=info.termination_rule,
        truncation_rule=info.truncation_rule,
        planning_gamma=gamma,
        planning_objective=f"Discounted expected return with gamma={gamma}",
        evaluation_objective="Undiscounted episode return in the real environment",
    )
