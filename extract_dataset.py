import zipfile
import os
import shutil

zip_path = r"C:\Users\Lenovo\Downloads\sem 5\SWE\dataset medical.zip"
target_dir = r"C:\Users\Lenovo\.gemini\antigravity\scratch\ecg_arrhythmia_xai"

print(f"Opening zip: {zip_path}")
with zipfile.ZipFile(zip_path, 'r') as z:
    names = z.namelist()
    print("Files in archive:")
    for name in names:
        print(f" - {name}")
    
    # Extract mitbih files
    for member in names:
        filename = os.path.basename(member)
        if filename in ["mitbih_train.csv", "mitbih_test.csv"]:
            target_path = os.path.join(target_dir, filename)
            print(f"Extracting {member} -> {target_path}...")
            with z.open(member) as source, open(target_path, "wb") as target:
                shutil.copyfileobj(source, target)
            print(f"Successfully extracted {filename} (Size: {os.path.getsize(target_path)} bytes)")

print("Extraction complete.")
