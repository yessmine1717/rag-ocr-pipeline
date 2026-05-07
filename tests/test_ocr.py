"""
Tests for the OCR module.
"""
from pathlib import Path
import pytest
from PIL import Image, ImageDraw, ImageFont

from core.ocr import extract_text, extract_text_from_folder


def create_test_image(tmp_path: Path, text: str = "TEST") -> Path:
    """Create a synthetic white PNG with text for testing."""
    image_path = tmp_path / "test_image.png"
    
    # Create a white image
    img = Image.new("RGB", (400, 100), color="white")
    draw = ImageDraw.Draw(img)
    
    # Draw text (use default font)
    draw.text((50, 30), text, fill="black")
    
    img.save(image_path)
    return image_path


def test_extract_text_returns_non_empty_string(tmp_path):
    """Test that extract_text returns a non-empty string for a synthetic image."""
    image_path = create_test_image(tmp_path, "HELLO WORLD")
    
    result = extract_text(image_path, backend="easyocr")
    
    assert isinstance(result, str)
    assert len(result) > 0


def test_extract_text_raises_file_not_found():
    """Test that extract_text raises FileNotFoundError for missing file."""
    with pytest.raises(FileNotFoundError):
        extract_text("nonexistent_file.png")


def test_extract_text_raises_value_error_for_unsupported_extension(tmp_path):
    """Test that extract_text raises ValueError for unsupported extension."""
    # Create a file with unsupported extension
    bad_file = tmp_path / "test.xyz"
    bad_file.write_text("dummy content")
    
    with pytest.raises(ValueError) as exc_info:
        extract_text(bad_file)
    
    assert "Unsupported file extension" in str(exc_info.value)
    assert ".xyz" in str(exc_info.value)


def test_extract_text_from_folder_processes_temp_dir(tmp_path):
    """Test that extract_text_from_folder processes a temp dir with one image."""
    # Create a test image in the temp directory
    create_test_image(tmp_path, "FOLDER TEST")
    
    results = extract_text_from_folder(tmp_path, backend="easyocr")
    
    assert isinstance(results, dict)
    assert len(results) == 1
    assert "test_image.png" in results
    assert len(results["test_image.png"]) > 0
