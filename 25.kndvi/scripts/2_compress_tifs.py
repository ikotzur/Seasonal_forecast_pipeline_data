# compress_tifs.py
import os
import sys
import glob
import time
from concurrent.futures import ProcessPoolExecutor
import rasterio

# ====================================================================
# CONFIGURATION
# ====================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Source directory with your current raw files
SRC_DIR = os.path.join(BASE_DIR, 'GEE_HLS_16day_kNDVI_Australia_Native30m')
# Destination directory for the optimized, compressed COGs
DST_DIR = os.path.join(BASE_DIR, 'GEE_HLS_16day_kNDVI_Australia_Native30m_compressed')

COG_PROFILE = {
    'driver': 'GTiff',
    'interleave': 'pixel',
    'tiled': True,
    'blockxsize': 512,
    'blockysize': 512,
    'compress': 'DEFLATE',
    'predictor': 2,       
    'num_threads': 'ALL_CPUS' 
}

def compress_single_file(file_pair):
    """
    Worker function to compress a single GeoTIFF file,
    verify its structural readability, and purge the uncompressed source.
    """
    src_path, dst_path = file_pair
    filename = os.path.basename(src_path)
    
    # Safety Check: If source is already missing, skip gracefully
    if not os.path.exists(src_path):
        return src_path, True, "Source already purged"
        
    try:
        # Phase 1: Stream and compress to destination path
        with rasterio.open(src_path) as src:
            meta = src.meta.copy()
            meta.update(COG_PROFILE)
            
            with rasterio.open(dst_path, 'w', **meta) as dst:
                for ij, window in src.block_windows():
                    data = src.read(window=window)
                    dst.write(data, window=window)
                    
        # Phase 2: Post-Processing Integrity Verification Loop
        verification_passed = False
        
        # 1. Physical file check
        if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
            try:
                # 2. Structural readability check (try opening the new compressed file)
                with rasterio.open(dst_path) as test_ds:
                    _ = test_ds.read(1, window=rasterio.windows.Window(0, 0, 10, 10))
                verification_passed = True
            except Exception as read_err:
                return src_path, False, f"Verification failed (unreadable): {read_err}"
        else:
            return src_path, False, "Verification failed (empty or missing output file)"
            
        # Phase 3: Safe Purge Phase
        if verification_passed:
            os.remove(src_path)
            return src_path, True, "Successfully compressed and uncompressed source purged"
            
    except Exception as e:
        # If writing failed, clean up the incomplete/corrupted destination file
        if os.path.exists(dst_path):
            os.remove(dst_path)
        return src_path, False, str(e)

if __name__ == "__main__":
    os.makedirs(DST_DIR, exist_ok=True)
    
    print("Scanning directory for raw GeoTIFF files...")
    all_tifs = sorted(glob.glob(os.path.join(SRC_DIR, "*.tif")))
    total_files = len(all_tifs)
    
    if total_files == 0:
        print(f"ℹ️ No raw .tif files found in {SRC_DIR}. Files may already be in compressed folder. Proceeding.")
        sys.exit(0)
        
    print(f" -> Found {total_files} files scheduled for compression.")
    
    # Match input files to their new compressed output paths
    tasks = []
    for src_path in all_tifs:
        filename = os.path.basename(src_path)
        dst_path = os.path.join(DST_DIR, filename)
        tasks.append((src_path, dst_path))
        
    # Determine cluster CPU allocations dynamically
    max_workers = int(os.environ.get('PBS_NCPUS', 4))
    print(f"Launching parallel compression engine using {max_workers} worker slots...")
    
    start_time = time.time()
    success_count = 0
    fail_count = 0
    
    # Process files concurrently across your PBS core allocation
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(compress_single_file, tasks)
        
        for idx, (path, status, message) in enumerate(results, 1):
            filename = os.path.basename(path)
            if status:
                success_count += 1
                if "Already exists" not in message:
                    print(f"[{idx}/{total_files}] ✅ Compressed: {filename}")
            else:
                fail_count += 1
                print(f"[{idx}/{total_files}] ❌ Failed: {filename} | Reason: {message}")
                
    elapsed = time.time() - start_time
    print(f"\n🏁 Processing complete!")
    print(f" -> Successfully Compressed: {success_count}/{total_files}")
    print(f" -> Failed: {fail_count}")
    print(f" -> Total Execution Time: {elapsed/60:.2f} minutes")