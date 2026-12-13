
def create_sample_file(tmp_path, filename="sample.md"):
    content = """
--- [PDF Page 1 | Book Page 10] ---

اين متن برای آزمایش سیستم پردازش اسناد ایجاد شده است.
سیستم باید بتواند متن فارسی را پاکسازی و نرمال سازی کند.
هر صفحه باید اطلاعات مربوط به شماره صفحه خود را حفظ کند.

این یک متن آزمایشی برای بررسی عملکرد Chunker است.
ما چند جمله مختلف داریم تا متن به قطعات کوچک تقسیم شود.
هدف بررسی ذخیره صحیح تمام قطعات در پایگاه داده است.

--- [PDF Page 2 | Book Page 11] ---

این بخش مربوط به صفحه دوم سند است.
اطلاعات صفحه دوم نیز باید به درستی ذخیره شود.
"""
    file_path = tmp_path / filename
    file_path.write_text(content, encoding="utf-8")
    return file_path


def test_complete_ingestion_flow(
    tmp_path,
    pipeline,
    vector_store,
):
    file_path = create_sample_file(tmp_path)

    indexed_count = pipeline.process_file(
        str(file_path),
        batch_size=2,
    )

    # At least one chunk must be indexed.
    assert indexed_count > 0

    # Database count must match the indexed chunk count.
    assert vector_store.count() == indexed_count

    # Check stored documents and metadata.
    stored = vector_store.collection.get(
        include=["documents", "metadatas"]
    )

    assert len(stored["documents"]) == indexed_count

    # Every chunk must retain its source filename.
    for metadata in stored["metadatas"]:
        assert metadata["filename"] == "sample.md"

    # Page metadata must be preserved.
    page_numbers = {
        metadata["pdf_page"]
        for metadata in stored["metadatas"]
    }

    assert 1 in page_numbers
    assert 2 in page_numbers


def test_ingestion_uses_batch_processing(
    tmp_path,
    pipeline,
    fake_embedder,
):
    file_path = create_sample_file(tmp_path)

    pipeline.process_file(
        str(file_path),
        batch_size=2,
    )

    # Every batch must contain at most two chunks.
    assert all(
        size <= 2
        for size in fake_embedder.batch_calls
    )

    # More than one batch should have been processed.
    assert len(fake_embedder.batch_calls) > 1


def test_ingestion_normalizes_persian_text(
    tmp_path,
    pipeline,
    vector_store,
):
    file_path = create_sample_file(tmp_path)

    pipeline.process_file(str(file_path))

    stored = vector_store.collection.get(
        include=["documents"]
    )

    all_text = " ".join(stored["documents"])

    # Arabic Yeh should be normalized to Persian Yeh.
    assert "اين" not in all_text
    assert "این" in all_text


def test_reindex_removes_old_chunks(
    tmp_path,
    pipeline,
    vector_store,
):
    file_path = create_sample_file(tmp_path)

    first_count = pipeline.process_file(str(file_path))

    assert first_count > 0
    assert vector_store.count() == first_count

    # Replace the original content with a shorter document.
    file_path.write_text(
        "This is a completely different replacement document.",
        encoding="utf-8",
    )

    second_count = pipeline.process_file(
        str(file_path),
        overwrite=True,
    )

    assert second_count > 0

    # Old chunks should not remain in the database.
    assert vector_store.count() == second_count


def test_ingestion_with_missing_file(
    pipeline,
    tmp_path,
):
    missing_file = tmp_path / "missing.md"

    import pytest

    with pytest.raises(FileNotFoundError):
        pipeline.process_file(str(missing_file))


def test_ingestion_with_invalid_file_type(
    pipeline,
    tmp_path,
):
    import pytest

    file_path = tmp_path / "sample.pdf"
    file_path.write_text("Test content", encoding="utf-8")

    with pytest.raises(ValueError):
        pipeline.process_file(str(file_path))
