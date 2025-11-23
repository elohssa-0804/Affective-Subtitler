import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from unittest.mock import MagicMock

# Mock dependencies that are not needed for this test
sys.modules["whisperx"] = MagicMock()
sys.modules["librosa"] = MagicMock()
sys.modules["torch"] = MagicMock()
sys.modules["transformers"] = MagicMock()
sys.modules["jieba"] = MagicMock()
sys.modules["numpy"] = MagicMock()

from utils import refine_chinese_segments

def test_refine_chinese_segments():
    # Mock data: A single segment containing two sentences
    # "你好，我是谁。" -> "Hello, who am I."
    mock_segments = [
        {
            "start": 0.0,
            "end": 2.0,
            "text": "你好，我是谁。",
            "words": [
                {"word": "你好", "start": 0.0, "end": 0.5},
                {"word": "，", "start": 0.5, "end": 0.6},
                {"word": "我", "start": 0.6, "end": 0.8},
                {"word": "是", "start": 0.8, "end": 1.0},
                {"word": "谁", "start": 1.0, "end": 1.5},
                {"word": "。", "start": 1.5, "end": 1.6}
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

    # Assertions
    assert len(refined) == 2, f"Expected 2 segments, got {len(refined)}"
    
    # Segment 1: "你好，"
    assert refined[0]['text'] == "你好，"
    assert refined[0]['start'] == 0.0
    assert refined[0]['end'] == 0.6
    
    # Segment 2: "我是谁。"
    assert refined[1]['text'] == "我是谁。"
    assert refined[1]['start'] == 0.6  # Should start after the comma
    assert refined[1]['end'] == 1.6    # Should end at last word end

    print("\nTest passed!")

if __name__ == "__main__":
    test_refine_chinese_segments()
