"""迁移期守卫：B8 交叉骨干对比复制品 vs 旧实现。

⚠️ 该安装函数需要真实 DITR 骨干（`backbone.img_enc`、4 级解码器）与分配器 `api`，
本地无数据/GPU 只能做**签名级**检查；真实前向必须在服务器验证。
"""
import inspect

from experiments.architecture.backbone_comparison import comparison as new
from pointcloud_lab import phase4_multimodal as live


def test_signature_matches():
    assert (inspect.signature(new.install_backbone_comparison)
            == inspect.signature(live.install_backbone_comparison))


def test_both_reject_unknown_method_shape_identically():
    """无 backbone 结构时两者都应在同一位置失败（而不是一边静默成功）。"""
    outcomes = []
    for module in (new, live):
        class _Model:
            pass
        try:
            module.install_backbone_comparison(_Model(), object(), "b8_cross_ptv3_dinov2", {})
            outcomes.append("ok")
        except Exception as error:                     # noqa: BLE001 - 只比较失败类型
            outcomes.append(type(error).__name__)
    assert outcomes[0] == outcomes[1]
