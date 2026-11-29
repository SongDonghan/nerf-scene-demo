"""用 VanillaDataManager 的 checkpoint 跑 ns-eval（绕开 eval_setup 里的 _target 重置）。

nerfstudio/utils/eval_utils.py:97 会执行：
    config.pipeline.datamanager._target = all_methods[config.method_name].pipeline.datamanager._target
即按方法名把 datamanager 强制打回 ParallelDataManager，而本机沙箱禁命名管道。
本脚本先把 all_methods 里该方法的目标类改成 VanillaDataManager，再调官方 ComputePSNR。

用法：python scripts/ns-eval-vanilla.py --load-config <config.yml> --output-path outputs/eval-xxx.json
"""
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_ns_run():
    spec = importlib.util.spec_from_file_location("ns_run_env", str(ROOT / "scripts" / "ns-run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-config", required=True)
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args(argv)

    load_ns_run().prepare_env()

    import yaml
    from nerfstudio.configs.method_configs import all_methods
    from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager

    cfg_path = Path(args.load_config)
    saved = yaml.load(cfg_path.read_text(encoding="utf-8"), Loader=yaml.Loader)
    method = saved.method_name
    target = saved.pipeline.datamanager._target
    print(f"[eval] method={method} 保存的 datamanager={target.__name__}")
    if target is VanillaDataManager:
        all_methods[method].pipeline.datamanager._target = VanillaDataManager
        print("[eval] 已把 all_methods 里的目标类改成 VanillaDataManager")

    from nerfstudio.scripts.eval import ComputePSNR

    ComputePSNR(load_config=cfg_path, output_path=Path(args.output_path)).main()
    return 0


if __name__ == "__main__":
    sys.exit(main())