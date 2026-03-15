import subprocess
import sys

def run_command(command):
    print(f"Running: {command}")
    result = subprocess.run(command, shell=True)
    if result.returncode != 0:
        print(f"Error running command: {command}")
        return False
    return True

def main():
    print("Starting verification of all tasks...")
    
    # 1. Verify LightGCN
    print("\n=== Verifying LightGCN ===")
    if not run_command("python scripts/train_lightgcn.py --dry-run"):
        print("LightGCN verification failed!")
        sys.exit(1)
        
    # 2. Verify DeepFM
    print("\n=== Verifying DeepFM ===")
    if not run_command("python scripts/train_new_models.py --model deepfm --dry-run"):
        print("DeepFM verification failed!")
        sys.exit(1)
        
    # 3. Verify DIN
    print("\n=== Verifying DIN ===")
    if not run_command("python scripts/train_new_models.py --model din --dry-run"):
        print("DIN verification failed!")
        sys.exit(1)
        
    print("\nAll verifications passed successfully!")

if __name__ == "__main__":
    main()
