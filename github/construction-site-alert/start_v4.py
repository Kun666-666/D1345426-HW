"""Prepare a local Python environment and launch the packaged V4 demo or exercise."""
from pathlib import Path
from ipaddress import ip_address
import os
import shutil
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements_v3.txt"


def probe():
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        return False
    try:
        from importlib import metadata
        from packaging.requirements import Requirement
        for line in REQUIREMENTS.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            req = Requirement(line)
            if not req.specifier.contains(metadata.version(req.name)):
                return False
        import cv2, torch, torchvision, sklearn, streamlit, imageio_ffmpeg
        from ultralytics import YOLO
        from sklearn.ensemble import ExtraTreesClassifier
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        return Path(ffmpeg).is_file() or shutil.which(ffmpeg) is not None
    except (ImportError, OSError, ValueError, RuntimeError):
        return False


def usable(python):
    if not python.is_file():
        return False
    try:
        check = subprocess.run([str(python), "-X", "utf8", str(Path(__file__).resolve()), "--probe"],
                               cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return check.returncode == 0
    except OSError:
        return False


def supported(python):
    if not python.is_file():
        return False
    try:
        return subprocess.run([str(python), "-c", "import sys; sys.exit(sys.version_info[:2]!=(3,12) or sys.maxsize<=2**32)"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except OSError:
        return False


def environment(install):
    if not REQUIREMENTS.is_file():
        raise ValueError("請完整解壓 ZIP 後，再從同一個資料夾啟動。")
    local = ROOT / ".venv" / "Scripts" / "python.exe"
    spare = ROOT / ".v4-env" / "Scripts" / "python.exe"
    candidates = [local, spare, Path(sys.executable)]
    if os.environ.get("VIRTUAL_ENV"):
        candidates.append(Path(os.environ["VIRTUAL_ENV"])/"Scripts"/"python.exe")
    if active := shutil.which("python"):
        candidates.append(Path(active))
    for p in dict.fromkeys(candidates):
        if usable(p):
            return p
    if not install:
        raise ValueError("套件尚未備齊。直接開啟 Demo 可建立本機環境。")
    dest = local if not local.parent.parent.exists() or supported(local) else spare
    if not supported(dest):
        if dest.parent.parent.exists():
            raise ValueError("現有虛擬環境無法執行。請將 ZIP 解壓到新的資料夾再啟動。")
        print("正在為本專題建立 Python 3.12 環境……", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(dest.parent.parent)], cwd=ROOT, check=True)
    print("第一次使用需要連網安裝套件；已下載的 pip 快取會重複使用。", flush=True)
    for attempt in range(2):
        try:
            subprocess.run([str(dest), "-m", "pip", "install", "-r", str(REQUIREMENTS)], cwd=ROOT, check=True)
            break
        except subprocess.CalledProcessError:
            if attempt:
                raise ValueError("套件安裝仍失敗。請關閉其他 Python 安裝視窗，確認此資料夾可寫入後再啟動。")
            print("套件安裝中斷，三秒後自動重試一次。", flush=True)
            time.sleep(3)
    if not usable(dest):
        raise ValueError("套件安裝後未通過載入檢查。請記下安裝視窗中的錯誤訊息。")
    return dest


def upload_port(host, preferred):
    with socket.socket() as sock:
        for port in range(preferred, preferred + 21):
            try:
                # Port 8519 belongs to the loopback-only duty desk.
                if port == 8519:
                    continue
                sock.bind((host, port))
                return port
            except OSError:
                continue
        sock.bind((host, 0))
        return sock.getsockname()[1]


def main(args):
    if args == ["--probe"]:
        return 0 if probe() else 1
    if args and args[0] != "--run-script" and args not in (["--prepare"], ["--check"], ["--lan"]):
        raise ValueError("用法：直接啟動 Demo，或使用 --prepare、--check、--lan、--run-script 檔名。")
    if args[:1] == ["--run-script"] and len(args) < 2:
        raise ValueError("請提供要執行的包內 Python 腳本。")
    python = environment(install=args != ["--check"])
    print(f"使用的 Python 環境：{python}", flush=True)
    if args in (["--prepare"], ["--check"]):
        print("V4 套件與影像編碼器已通過檢查。", flush=True)
        return 0
    if args[:1] == ["--run-script"]:
        target = (ROOT / args[1]).resolve()
        if not target.is_relative_to(ROOT) or not target.is_file() or target.suffix != ".py":
            raise ValueError("找不到包內指定的 .py 檔。")
        env = os.environ.copy()
        env.setdefault("CONSTRUCTION_NOTIFY_PORT", "8519")
        return subprocess.call([str(python), "-X", "utf8", str(target), *args[2:]], cwd=ROOT, env=env)
    lan = args == ["--lan"]
    host = "0.0.0.0" if lan else "127.0.0.1"
    port = upload_port(host,8512 if lan else 8514)
    print(f"工地告警上傳站 http://127.0.0.1:{port}/", flush=True)
    if lan:
        print("本次開放區網上傳。請在可信任的區網中使用，手機或另一台電腦須連到同一個網路。", flush=True)
        try:
            addresses = sorted({a[4][0] for a in socket.getaddrinfo(socket.gethostname(),None,socket.AF_INET)})
        except OSError:
            addresses = []
        for address in addresses:
            value = ip_address(address)
            if value.is_private and not (value.is_loopback or value.is_link_local or value.is_unspecified):
                print(f"區網候選網址 http://{address}:{port}/", flush=True)
        print(f"請選上方與手機同網段的位址。若沒有列出，請用 http://〈這台電腦的區網 IPv4〉:{port}/ 。",flush=True)
    print("上傳站可複製網址手動開啟。值班台在伺服器電腦開啟 http://127.0.0.1:8519/ 。", flush=True)
    print("展示期間請保留這個視窗；按 Ctrl+C 可關閉上傳站。", flush=True)
    env = os.environ.copy()
    env.update(CONSTRUCTION_NOTIFY_PORT="8519", CONSTRUCTION_DEMO_TRACK="V4", V3_LAN_UPLOAD="1" if lan else "0", STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    return subprocess.call([str(python), "-X", "utf8", "-m", "streamlit", "run", "v3_demo.py",
                            "--server.address", host, "--server.port", str(port),
                            "--server.headless", "true" if lan else "false", "--browser.gatherUsageStats", "false"],
                           cwd=ROOT, env=env)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr, flush=True)
        raise SystemExit(1)
