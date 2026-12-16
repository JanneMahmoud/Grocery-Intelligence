"""
check_setup.py
--------------
Run this ONCE after installing everything:   python check_setup.py

It checks Python, Java, Hadoop winutils (Windows only), starts Spark,
writes and reads a tiny Parquet file, and confirms the six raw CSVs are in
data/raw/. Each line prints OK or a clear message saying what to fix.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

problems = []


def ok(msg):
    print(f"  [OK]   {msg}")


def fail(msg):
    print(f"  [FIX]  {msg}")
    problems.append(msg)


print("\n1) Python")
v = sys.version_info
if (3, 10) <= (v.major, v.minor) <= (3, 11):
    ok(f"Python {platform.python_version()}  ({sys.executable})")
else:
    fail(f"Python {platform.python_version()} found - this project is tested with Python 3.11")

print("\n2) Java (Spark runs on Java)")
java = shutil.which("java")
java_home = os.environ.get("JAVA_HOME")
if not java:
    fail("java not found. Install Java 17 (Eclipse Temurin) and set JAVA_HOME")
else:
    out = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr
    # Some setups print "Picked up ..." lines first, so find the "version" line
    version_lines = [line for line in out.splitlines() if "version" in line]
    first_line = version_lines[0] if version_lines else "unknown"
    if '"17' in first_line or '"11' in first_line:
        ok(f"{first_line}")
    else:
        fail(f"{first_line} - Spark 3.5 needs Java 17 (or 11). Install Temurin 17")
    if java_home:
        ok(f"JAVA_HOME = {java_home}")
    else:
        fail("JAVA_HOME is not set (see README, step 2)")

if platform.system() == "Windows":
    print("\n3) Hadoop winutils (Windows only - needed to write Parquet)")
    hadoop_home = os.environ.get("HADOOP_HOME")
    if not hadoop_home:
        fail("HADOOP_HOME is not set (see README, step 3)")
    else:
        bin_dir = Path(hadoop_home) / "bin"
        for f in ["winutils.exe", "hadoop.dll"]:
            if (bin_dir / f).exists():
                ok(f"{bin_dir / f}")
            else:
                fail(f"{bin_dir / f} is missing")
        if str(bin_dir).lower() not in os.environ.get("PATH", "").lower():
            fail(f"{bin_dir} is not on PATH (see README, step 3)")

print("\n4) Python packages")
for pkg in ["pyspark", "pandas", "pyarrow"]:
    try:
        mod = __import__(pkg)
        ok(f"{pkg} {mod.__version__}")
    except ImportError:
        fail(f"{pkg} is not installed - run: pip install -r requirements.txt")

print("\n5) Raw data files in data/raw/")
from src.config import RAW_FILES, PROCESSED_DIR  # noqa: E402

for name, path in RAW_FILES.items():
    if path.exists():
        ok(f"{path.name:<28} {path.stat().st_size / 1024**2:8.1f} MB")
    else:
        fail(f"{path.name} not found in {path.parent}")

print("\n6) Spark test (start Spark, write and read a small Parquet file)")
if not problems:
    try:
        from src.config import get_spark
        spark = get_spark("SetupCheck")
        test_path = PROCESSED_DIR / "_setup_test.parquet"
        spark.range(1000).write.mode("overwrite").parquet(str(test_path))
        n = spark.read.parquet(str(test_path)).count()
        shutil.rmtree(test_path, ignore_errors=True)
        ok(f"Spark {spark.version} started, wrote and read {n} rows")
        ok(f"Driver memory: {spark.conf.get('spark.driver.memory')}")
        spark.stop()
    except Exception as e:  # show the first line of the error only
        fail(f"Spark test failed: {str(e).splitlines()[0]}")
else:
    print("  (skipped - fix the items above first)")

print("\n" + ("All checks passed. You can run notebooks/01_big_data_analysis.py"
              if not problems else f"{len(problems)} item(s) to fix - see [FIX] lines above."))
