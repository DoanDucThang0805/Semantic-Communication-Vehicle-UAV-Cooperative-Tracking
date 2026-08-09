"""Logic lõi của bài toán -- thuần tính toán, không đọc/ghi đĩa.

Chuỗi xử lý đi theo đúng thứ tự này:

1. ``geometry``    -- đưa quan sát của UAV về hệ tọa độ của xe;
2. ``association`` -- xác định object nào của UAV là cùng vật thể với object
   nào của xe (và quan trọng hơn: object nào **chỉ** UAV thấy);
3. ``tracking``    -- theo dõi từng vật thể qua thời gian, duy trì "niềm tin"
   của xe gồm vị trí, độ bất định và thời gian kể từ tin UAV gần nhất;
4. ``utility``     -- đo giá trị thật của một tin (giảm được bao nhiêu mét sai
   số) và mô tả tin đó bằng các đặc trưng xe quan sát được;
5. ``policy``      -- quyết định có gửi tin hay không, và mô hình kênh truyền
   quyết định tin có tới nơi hay không.
"""

from .association import (
    DEFAULT_GATE_M,
    AssociationResult,
    associate_objects,
    center_distance_matrix,
)
from .geometry import pose_to_pose, pose_to_world, transform_points
from .tracking import NEVER_UPDATED_EXTERNALLY, KalmanTracker, Track
from .policy import (
    InnovationPolicy,
    LearnedPolicy,
    NoCooperationPolicy,
    PeriodicPolicy,
    Policy,
    RandomPolicy,
    SendAllPolicy,
    SendContext,
    UncertaintyPolicy,
    deterministic_uniform,
    is_delivered,
    rule_based_policies,
)
from .utility import (
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    MISS_PENALTY_M,
    PACKET_BITS,
    ChannelState,
    assert_no_leakage,
    candidate_features,
    counterfactual_utility,
    is_beneficial,
)

__all__ = [
    "DEFAULT_GATE_M",
    "InnovationPolicy",
    "LearnedPolicy",
    "NoCooperationPolicy",
    "PeriodicPolicy",
    "Policy",
    "RandomPolicy",
    "SendAllPolicy",
    "SendContext",
    "UncertaintyPolicy",
    "deterministic_uniform",
    "is_delivered",
    "rule_based_policies",
    "FEATURE_COLUMNS",
    "FORBIDDEN_FEATURE_COLUMNS",
    "MISS_PENALTY_M",
    "NEVER_UPDATED_EXTERNALLY",
    "PACKET_BITS",
    "AssociationResult",
    "ChannelState",
    "KalmanTracker",
    "Track",
    "assert_no_leakage",
    "associate_objects",
    "candidate_features",
    "center_distance_matrix",
    "counterfactual_utility",
    "is_beneficial",
    "pose_to_pose",
    "pose_to_world",
    "transform_points",
]
