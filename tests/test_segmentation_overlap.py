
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

def test_refine_chinese_segments_overlap():
    # Case: Punctuation attached to the beginning of the next sentence
    # Previous: "你好"
    # Next word: "，我是" (Comma + start of next sentence)
    # Expected: Split after comma. Segment 1: "你好，", Segment 2: "我是..."
    
    mock_segments = [
        {
            "start": 0.0,
            "end": 2.0,
            "text": "你好，我是谁。",
            "words": [
                {"word": "你好", "start": 0.0, "end": 0.5, "chars": [
                    {"char": "你", "start": 0.0, "end": 0.25},
                    {"char": "好", "start": 0.25, "end": 0.5}
                ]},
                # This is the problematic word: Punctuation + Next Sentence Start
                {"word": "，我是", "start": 0.5, "end": 1.0, "chars": [
                    {"char": "，", "start": 0.5, "end": 0.6},
                    {"char": "我", "start": 0.6, "end": 0.8},
                    {"char": "是", "start": 0.8, "end": 1.0}
                ]},
                {"word": "谁", "start": 1.0, "end": 1.5, "chars": [
                    {"char": "谁", "start": 1.0, "end": 1.5}
                ]},
                {"word": "。", "start": 1.5, "end": 1.6, "chars": [
                    {"char": "。", "start": 1.5, "end": 1.6}
                ]}
            ]
        }
    ]

    print("Original segments:")
    for s in mock_segments:
        print(f"Text: {s['text']}")
        for w in s['words']:
            print(f"  Word: '{w['word']}'")

    refined = refine_chinese_segments(mock_segments)

    print("\nRefined segments:")
    for s in refined:
        print(f"Segment: '{s['text']}' Start: {s['start']} End: {s['end']}")

    # Current behavior (Bug):
    # "，我是" has punctuation, so it splits AFTER this word.
    # Result: "你好，我是" (Segment 1), "谁。" (Segment 2)
    
    # Desired behavior:
    # Split inside "，我是".
    # Segment 1: "你好，"
    # Segment 2: "我是谁。"

    # Check if we achieved the desired behavior
    # We expect "你好，" to be the first segment text
    if refined[0]['text'] == "你好，":
        print("\nSUCCESS: Segment split correctly after punctuation.")
    else:
        print(f"\nFAILURE: Segment 1 text is '{refined[0]['text']}', expected '你好，'")

    assert len(refined) == 2
    assert refined[0]['text'] == "你好，"
    assert refined[1]['text'] == "我是谁。"

if __name__ == "__main__":
    try:
        test_refine_chinese_segments_overlap()
    except AssertionError as e:
        print(f"\nAssertion Failed: {e}")
    except Exception as e:
        print(f"\nError: {e}")
