import h5py
import sys
import numpy as np

def print_structure(name, obj):
    print(name)

if __name__ == "__main__":
    h5_path = "data/PRLs/PRL_dataset.h5"
    try:
        with h5py.File(h5_path, 'r') as f:
            print(f"Keys in root: {list(f.keys())}")
            
            # Check unique values in labels to debug "index 11 out of bounds"
            if 'labels' in f:
                print("Checking values > 2 in ALL label volumes...")
                outliers_found = False
                n_samples = f['labels'].shape[0]
                
                for i in range(n_samples):
                    lbl = f['labels'][i]
                    # Fast check max
                    if np.max(lbl) > 2:
                        unique = np.unique(lbl)
                        print(f"Sample {i} has values: {unique}")
                        outliers_found = True
                        
                if not outliers_found:
                    print("No values > 2 found in the entire dataset.")

            for k in f.keys():
                print(f"{k}: {f[k].shape if hasattr(f[k], 'shape') else 'Group'}")
                if k in ['sessions', 'subject_ids']:
                     print(f"  First 5: {f[k][:5]}")
    except Exception as e:
        print(f"Error: {e}")
