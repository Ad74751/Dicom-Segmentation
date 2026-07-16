import sys
import os
import gdown
from pathlib import Path

def main():
    if len(sys.argv) < 2:
        print("ERROR: No URL provided.")
        sys.exit(1)
        
    url = sys.argv[1].strip()
    # Strip any enclosing quotes from the URL
    if (url.startswith('"') and url.endswith('"')) or (url.startswith("'") and url.endswith("'")):
        url = url[1:-1]
        
    raw_dir = Path("raw_data")
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Initializing download from Google Drive URL: {url}")
    print(f"Output directory: {raw_dir.resolve()}\n")
    
    try:
        if "folders/" in url or "drive/folders/" in url:
            print("Detected folder link. Downloading folder...")
            # gdown.download_folder downloads files from the folder to the output directory
            gdown.download_folder(url=url, output=str(raw_dir), quiet=False)
        else:
            print("Detected file link. Downloading file...")
            # gdown.download downloads the file to the output directory
            gdown.download(url=url, output=str(raw_dir), quiet=False, fuzzy=True)
        print("\nDownload completed successfully!")
    except Exception as e:
        print(f"\nERROR: Download failed: {e}")
        print("Please verify that:")
        print("1. The Google Drive link is public (set to 'Anyone with the link').")
        print("2. You have internet connectivity.")
        sys.exit(1)

if __name__ == "__main__":
    main()
