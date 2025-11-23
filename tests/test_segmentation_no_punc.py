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

def test_refine_chinese_segments_no_punc_long():
    # Mock data: A long segment with NO punctuation
    # "拍大鑫如果你想成為傳奇冒險家" (13 chars) - let's make it longer
    # "拍大鑫如果你想成為傳奇冒險家吹哎哎腳底你就知道" (23 chars)
    # Assume there is a pause after "冒險家" (adventurer)
    
    # Word 1: 拍大鑫 (0.0 - 1.0)
    # Word 2: 如果 (1.0 - 1.5)
    # Word 3: 你 (1.5 - 1.7)
    # Word 4: 想 (1.7 - 1.9)
    # Word 5: 成為 (1.9 - 2.5)
    # Word 6: 傳奇 (2.5 - 3.0)
    # Word 7: 冒險家 (3.0 - 4.0)
    # -- PAUSE (4.0 - 5.0) -- 1.0s gap
    # Word 8: 吹 (5.0 - 5.5)
    # ...
    
    mock_segments = [
        {
            "start": 0.0,
            "end": 10.0,
            "text": "拍大鑫如果你想成為傳奇冒險家吹哎哎腳底你就知道",
            "words": [
                {"word": "拍大鑫", "start": 0.0, "end": 1.0},
                {"word": "如果", "start": 1.0, "end": 1.5},
                {"word": "你", "start": 1.5, "end": 1.7},
                {"word": "想", "start": 1.7, "end": 1.9},
                {"word": "成為", "start": 1.9, "end": 2.5},
                {"word": "傳奇", "start": 2.5, "end": 3.0},
                {"word": "冒險家", "start": 3.0, "end": 4.0},
                # Big gap here: 4.0 -> 5.0
                {"word": "吹", "start": 5.0, "end": 5.5},
                {"word": "哎哎", "start": 5.5, "end": 6.0},
                {"word": "腳底", "start": 6.0, "end": 6.5},
                {"word": "你", "start": 6.5, "end": 6.7},
                {"word": "就", "start": 6.7, "end": 6.9},
                {"word": "知道", "start": 6.9, "end": 7.5}
            ]
        }
    ]

    print("Original segments:")
    for s in mock_segments:
        print(s)

    refined = refine_chinese_segments(mock_segments)

    print("\nRefined segments:")
    for s in refined:
        print(s)

    # With current logic, this will NOT split because there is no punctuation.
    # We WANT it to split because of the gap (4.0 -> 5.0)
    
    # If it splits, we expect > 1 segment
    if len(refined) > 1:
        print("SUCCESS: Split occurred.")
    else:
        print("FAILURE: No split occurred.")

if __name__ == "__main__":
    test_refine_chinese_segments_no_punc_long()
