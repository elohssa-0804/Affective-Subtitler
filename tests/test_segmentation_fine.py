
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from unittest.mock import MagicMock

# Mock dependencies
sys.modules["whisperx"] = MagicMock()
sys.modules["librosa"] = MagicMock()
sys.modules["torch"] = MagicMock()
sys.modules["transformers"] = MagicMock()
sys.modules["jieba"] = MagicMock()
sys.modules["numpy"] = MagicMock()

from utils import refine_chinese_segments

def test_refine_chinese_segments_fine_grained():
    # Case: Two distinct sentences separated by a small gap (0.3s) and no punctuation.
    # Sentence 1: "我怕曹操打过来" (I fear Cao Cao will attack)
    # Gap: 0.3s
    # Sentence 2: "怕曹操要是敢打" (Fear if Cao Cao dares to attack)
    
    # Current default max_gap is 0.5s, so this will be merged.
    # Desired: Split into two segments.
    
    mock_segments = [
        {
            "start": 1.0,
            "end": 5.0,
            "text": "我怕曹操打过来怕曹操要是敢打",
            "words": [
                # Sentence 1
                {"word": "我", "start": 1.0, "end": 1.2},
                {"word": "怕", "start": 1.2, "end": 1.4},
                {"word": "曹操", "start": 1.4, "end": 1.8},
                {"word": "打", "start": 1.8, "end": 2.0},
                {"word": "过来", "start": 2.0, "end": 2.4},
                
                # Gap: 2.4 -> 2.7 (0.3s)
                
                # Sentence 2
                {"word": "怕", "start": 2.7, "end": 2.9},
                {"word": "曹操", "start": 2.9, "end": 3.3},
                {"word": "要是", "start": 3.3, "end": 3.7},
                {"word": "敢", "start": 3.7, "end": 3.9},
                {"word": "打", "start": 3.9, "end": 4.1}
            ]
        }
    ]

    print("Original segments:")
    for s in mock_segments:
        print(f"Text: {s['text']}")
        for i, w in enumerate(s['words']):
            if i > 0:
                gap = w['start'] - s['words'][i-1]['end']
                print(f"  Gap: {gap:.2f}s")
            print(f"  Word: '{w['word']}' ({w['start']} - {w['end']})")

    # Run with default parameters first
    print("\n--- Running with defaults (max_gap=0.5) ---")
    refined_default = refine_chinese_segments(mock_segments)
    for s in refined_default:
        print(f"Segment: '{s['text']}'")
        
    # We expect this to be 1 segment currently
    if len(refined_default) == 1:
        print("Result: Merged (As expected with current defaults)")
    else:
        print("Result: Split (Unexpected with current defaults)")

    # Now we want to verify if we can force a split by tuning parameters
    # or if we need logic changes.
    
    # Let's try to simulate what happens if we change the default in the function
    # (We can't change the default from here without modifying the code, 
    # but we can pass arguments if the function accepts them, which it does)
    
    print("\n--- Running with stricter parameters (max_gap=0.25) ---")
    refined_strict = refine_chinese_segments(mock_segments, max_gap=0.25)
    for s in refined_strict:
        print(f"Segment: '{s['text']}'")

    if len(refined_strict) == 2:
        print("Result: Split correctly with max_gap=0.25")
    else:
        print("Result: Still merged")

if __name__ == "__main__":
    test_refine_chinese_segments_fine_grained()
