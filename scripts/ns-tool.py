"""nerfstudio 官方 CLI 的包装器：先 prepare_env() 再调用对应 entrypoint。

直接跑 ns-eval / ns-viewer / ns-render 会漏掉 ns-run.py 里的环境准备（TORCH_EXTENSIONS_DIR、
CUDA_HOME、vcvars、TEMP 重定向），在受限账户下 gsplat 会往 %LOCALAPPDATA%\\torch_extensions
重新编译并撞 PermissionError: [WinError 5]；CUDA_HOME 也会退回系统路径导致 nvcc 找不到头文件。

用法：
    python scripts/ns-tool.py eval   --load-config <cfg> --output-path out.json
    python scripts/ns-tool.py viewer --load-config <cfg>
    python scripts/ns-tool.py render camera-path --load-config <cfg> --camera-path-filename ... 
    python scripts/ns-tool.py export --load-config <cfg> --output-dir exports/
"""
import importlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TARGETS = {
    "eval": ("nerfstudio.scripts.eval", "entrypoint"),
    "viewer": ("nerfstudio.scripts.viewer.run_viewer", "entrypoint"),
    "render": ("nerfstudio.scripts.render", "entrypoint"),
    "export": ("nerfstudio.scripts.exporter", "entrypoint"),
    "process-data": ("nerfstudio.scripts.process_data", "entrypoint"),
}


def load_ns_run():
    """复用 ns-run.py 的 prepare_env()，避免两份环境逻辑漂移。"""
    spec = importlib.util.spec_from_file_location("ns_run_env", str(ROOT / "scripts" / "ns-run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in TARGETS:
        print("用法: python scripts/ns-tool.py {%s} [nerfstudio 参数...]" % ",".join(TARGETS))
        return 2
    tool, rest = argv[0], argv[1:]
    load_ns_run().prepare_env()
    module_name, attr = TARGETS[tool]
    sys.argv = ["ns-" + tool] + rest
    getattr(importlib.import_module(module_name), attr)()
    return 0


if __name__ == "__main__":
    sys.exit(main())