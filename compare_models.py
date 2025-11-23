import utils
import sys
import os

def compare(file_path):
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        return

    print(f"Comparing models on: {file_path}")
    
    print("\n--- Running Audio Only (Alpha=0.0) ---")
    results_audio = utils.process_audio_pipeline(file_path, alpha=0.0)
    
    print("\n--- Running Audio + Text (Alpha=0.3) ---")
    results_fusion = utils.process_audio_pipeline(file_path, alpha=0.3)
    
    print("\n" + "="*60)
    print(f"{'Time':<15} | {'Text':<30} | {'Audio Only':<15} | {'Audio + Text':<15}")
    print("-" * 80)
    
    changes = 0
    for r_a, r_f in zip(results_audio, results_fusion):
        time_str = f"{r_a['start']:.1f}-{r_a['end']:.1f}s"
        text_preview = (r_a['text'][:27] + '...') if len(r_a['text']) > 27 else r_a['text']
        
        emo_a = r_a['emotion']
        emo_f = r_f['emotion']
        
        if emo_a != emo_f:
            changes += 1
            print(f"{time_str:<15} | {text_preview:<30} | {emo_a:<15} | {emo_f:<15} <--- CHANGED")
        else:
            print(f"{time_str:<15} | {text_preview:<30} | {emo_a:<15} | {emo_f:<15}")
            
    print("="*60)
    print(f"Total Segments: {len(results_audio)}")
    print(f"Changed Predictions: {changes}")
    print(f"Impact Rate: {changes/len(results_audio)*100:.1f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python compare_models.py <path_to_audio_file>")
    else:
        compare(sys.argv[1])
