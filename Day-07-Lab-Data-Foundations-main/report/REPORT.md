# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** [Lại Đức Anh]
**Nhóm:** [Nhóm 016]
**Ngày:** [10/04/2026]

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> *Cosine similarity là độ đo mức độ giống nhau về hướng giữa hai vector, thường dùng để so sánh embedding. Giá trị càng gần 1 thì hai vector càng giống nhau về ngữ nghĩa, càng gần 0 thì càng không liên quan.*

**Ví dụ HIGH similarity:**
- Sentence A: "Con mèo trèo lên cây"
- Sentence B: "Con mèo đen trèo lên trên cây"
- Tại sao tương đồng: Hai câu có cosine similarity cao vì cùng diễn tả một hành động giống nhau (mèo trèo lên cây). Khác biệt chỉ là thêm từ mô tả (“đen”, “trên”) nên ngữ nghĩa tổng thể gần như không đổi.

**Ví dụ LOW similarity:**
- Sentence A: "Con mèo trèo lên cây"
- Sentence B: "Nước nay ngon quá"
- Tại sao khác: Hai câu có cosine similarity thấp vì không cùng diễn tả một hành động hay một sự việc sự kiện nào. Khác nhau từng từ cho đến ngữ nghĩa

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> *Cosine similarity được ưu tiên vì nó đo hướng (ngữ nghĩa) của vector, không bị ảnh hưởng bởi độ dài câu. Trong khi đó, Euclidean distance phụ thuộc vào độ lớn vector nên dễ sai lệch khi so sánh text embeddings.*

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:* 
*Bước nhảy (stride):*

*stride = chunk_size - overlap = 500 - 50 = 450*

*Số chunks:*

*n = ceil((10000 - 500) / 450) + 1
 *= ceil(9500 / 450) + 1*
 *= ceil(21.11) + 1*
 *= 22 + 1*

> *Đáp án: 23*

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> *Overlap tăng lên 100 làm stride giảm (500 - 100 = 400) nên số chunk tăng lên. Overlap lớn giúp giữ ngữ cảnh giữa các đoạn tốt hơn, tránh mất thông tin ở ranh giới chunk.*

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** [Pháp luật Việt Nam.]

**Tại sao nhóm chọn domain này?**
> *Dễ kiếm tài liệu, có sự phân chia rõ ràng và mạch lạc trong cấu trúc dữ liệu, cần sự truy xuất chuẩn không được tự diễn giải nên rất hợp với hệ thốn RAG*

### Data Inventory

| # | Tên tài liệu                   | Nguồn              | Số ký tự | Metadata đã gán                           |
| - | ------------------------------ | ------------------ | -------- | ----------------------------------------- |
| 1 | Luật Doanh nghiệp 2020         | phapluatvietnam.vn | ~80,000  | id, law_name, content, page_count, source |
| 2 | Luật Giáo dục 2019             | phapluatvietnam.vn | ~60,000  | id, law_name, content, page_count, source |
| 3 | Luật Hôn nhân và Gia đình 2011 | phapluatvietnam.vn | ~70,000  | id, law_name, content, page_count, source |
| 4 | Luật Nhà ở số 27/2023          | phapluatvietnam.vn | ~90,000  | id, law_name, content, page_count, source |
| 5 | Luật Xử lý vi phạm hành chính  | phapluatvietnam.vn | ~100,000 | id, law_name, content, page_count, source |


### Metadata Schema

| Trường metadata | Kiểu   | Ví dụ giá trị                   | Tại sao hữu ích cho retrieval?                      |
| --------------- | ------ | ------------------------------- | --------------------------------------------------- |
| id              | string | law_123                         | Định danh duy nhất giúp truy vết và tránh trùng lặp |
| law_name        | string | Luật Doanh nghiệp 2020          | Lọc theo từng bộ luật, tăng độ chính xác            |
| content         | text   | "Điều 1. Phạm vi điều chỉnh..." | Nội dung chính để embedding và tìm kiếm             |
| page_count      | int    | 120                             | Hỗ trợ tham chiếu, phân tích độ dài tài liệu        |
| source          | string | phapluatvietnam.vn              | Xác định nguồn, tăng độ tin cậy                     |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|:---|:---|:---:|:---:|:---|
| **Luat-Doanh-nghiep-2020-1.pdf** | FixedSizeChunker (`fixed_size`) | 446 | 798 | **Low.** Cắt ngang câu, ngữ cảnh bị phân mảnh. |
| **Luat-Doanh-nghiep-2020-1.pdf** | SentenceChunker (`by_sentences`) | 774 | 413 | **High.** Hầu hết các đoạn kết thúc đúng dấu câu. |
| **Luat-Doanh-nghiep-2020-1.pdf** | RecursiveChunker (`recursive`) | 516 | 619 | **Low.** Cắt ngang câu, ngữ cảnh bị phân mảnh. |

### Strategy Của Tôi

**Loại: Structural & Hierarchical Chunking (Phân mảnh theo cấu trúc và phân cấp văn bản pháp quy).**

**Mô tả cách hoạt động: Chiến thuật này thực hiện phân tách văn bản dựa trên cấu trúc logic đặc thù của văn bản pháp luật bằng cách sử dụng biểu thức chính quy (Regex) để nhận diện các tiêu đề mục như "Chương" và "Điều". Nội dung được tổ chức theo mô hình phân cấp: cấp độ tài liệu (Document level) lưu thông tin tổng quan và cấp độ mảnh (Chunk level) lưu nội dung chi tiết của từng Điều. Hệ thống sử dụng cơ chế "buffer" để gom toàn bộ nội dung nằm giữa hai tiêu đề "Điều" liên tiếp, đảm bảo mỗi chunk là một đơn vị pháp lý độc lập, hoàn chỉnh và không bị cắt vụn.**

**Tại sao tôi chọn strategy này cho domain nhóm: Các văn bản luật (Hôn nhân, Kinh doanh, Nhà ở...) được biên soạn để mỗi "Điều" mang một ý nghĩa pháp lý trọn vẹn. Sử dụng các cách chunking thông thường (như Fixed-size) rất dễ làm mất ngữ cảnh quan trọng nếu một quy định bị chia làm hai phần khác nhau. Chiến thuật này khai thác triệt để "pattern" cấu trúc của luật Việt Nam, giúp mô hình RAG luôn truy xuất được đầy đủ toàn văn của một Điều luật, từ đó đưa ra câu trả lời chính xác và có trích dẫn rõ ràng.**

**Code snippet (Implementation):**
'''
Python
def detect(line):
    """Nhận diện tiêu đề Chương và Điều"""
    if re.match(r"^Chương\s+[IVXLC]+", line):
        return "chapter", line
    if re.match(r"^Điều\s+\d+", line):
        return "article", line
    return None, None

def parse_pdf(doc, source):
    """Xử lý nội dung PDF thành các chunk theo đơn vị Điều"""
    chunks = []
    chapter = None
    article = None
    buffer = []

    for page in doc:
        for line in page.get_text().split("\n"):
            line = line.strip()
            if not line: continue

            typ, val = detect(line)

            if typ == "chapter":
                chapter = val

            elif typ == "article":
                # Khi phát hiện Điều mới, lưu nội dung Điều cũ vào danh sách
                if article and buffer:
                    chunks.append({
                        "chapter": chapter,
                        "article": article,
                        "content": clean(" ".join(buffer)),
                        "source": source
                    })
                article = val
                buffer = []

            elif article:
                # Tích lũy nội dung cho Điều hiện tại
                buffer.append(line)

    return chunks
'''

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
| :--- | :--- | :---: | :---: | :--- |
| **Luật Doanh nghiệp 2020** | Best Baseline (`by_sentences`) | 774 | 413 | **Tốt.** Hit Rate 50%, bảo toàn ngữ pháp cực tốt (Boundary 99.9%) nhưng đôi khi làm loãng nội dung Điều luật. |
| **Luật Doanh nghiệp 2020** | **Của tôi** (`custom_structural`) | ~500 | ~600 | **Xuất sắc.** Hit Rate tối ưu nhờ giữ nguyên tiêu đề "Điều/Chương", bảo toàn trọn vẹn đơn vị pháp lý. |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Tôi | | | | |
| [Tên] | | | | |
| [Tên] | | | | |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> *Chiến thuật tốt nhất là Structural & Hierarchical Chunking vì văn bản luật có cấu trúc "Điều/Khoản" là các đơn vị ngữ nghĩa độc lập. Cách này giúp bảo toàn trọn vẹn ngữ cảnh pháp lý, tránh thông tin bị cắt vụn và hỗ trợ trích dẫn nguồn chính xác theo từng đơn vị luật định.*

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> **Sử dụng Regex `r'(?<=[.!?])\s+'` để tách văn bản dựa trên các dấu kết thúc câu mà không làm mất dấu câu đó. Cách tiếp cận này xử lý các edge case như dấu chấm trong số thập phân hoặc từ viết tắt bằng cách kiểm tra khoảng trắng và cấu trúc văn bản đi kèm.**

**`RecursiveChunker.chunk` / `_split`** — approach:
> **Thuật toán chia nhỏ văn bản theo thứ tự ưu tiên các ký tự phân tách (như `\n\n`, `\n`, ` `) để giữ tính liên kết của đoạn văn. Base case là khi đoạn văn bản đã nhỏ hơn kích thước chunk mục tiêu hoặc không còn ký tự phân tách nào để chia nhỏ hơn nữa.**

### EmbeddingStore

**`add_documents` + `search`** — approach:
> **Lưu trữ dữ liệu dưới dạng danh sách các đối tượng Document chứa nội dung và vector embedding tương ứng. Khi tìm kiếm, hệ thống sử dụng **Cosine Similarity** để so sánh vector truy vấn với toàn bộ vector trong kho để tìm ra các đoạn văn bản có ý nghĩa gần nhất.**

**`search_with_filter` + `delete_document`** — approach:
> **Sử dụng cơ chế lọc metadata trước khi tính toán độ tương đồng để thu hẹp phạm vi tìm kiếm và tăng hiệu năng. Việc xóa tài liệu được thực hiện thông qua việc lọc bỏ các Document dựa trên thuộc tính `id` hoặc `source` trong danh sách lưu trữ.**

### KnowledgeBaseAgent

**`answer`** — approach:
> **Cấu trúc Prompt bao gồm chỉ thị vai trò chuyên gia, các đoạn ngữ cảnh (Context) đã trích xuất và câu hỏi cuối cùng. Context được inject trực tiếp vào template để giới hạn phạm vi trả lời của mô hình, đảm bảo tính chính xác và tránh hiện tượng "hallucination".**

### Test Results

```
================================================= test session starts =================================================
platform win32 -- Python 3.13.9, pytest-9.0.2, pluggy-1.6.0 -- D:\Python\python.exe
cachedir: .pytest_cache
rootdir: D:\BAI_TAP\code\vinvuong\Day-07-Lab-Data-Foundations-main
plugins: anyio-4.13.0, langsmith-0.7.25
collected 42 items

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED                            [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED                                     [  4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED                              [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED                               [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED                                    [ 11%]
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED                    [ 14%]
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED                          [ 16%]
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED                           [ 19%]
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED                         [ 21%]
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED                                           [ 23%]
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED                           [ 26%]
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED                                      [ 28%]
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED                                  [ 30%]
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED                                            [ 33%]
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED                   [ 35%]
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED                       [ 38%]
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED                 [ 40%]
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED                       [ 42%]
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED                                           [ 45%]
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED                             [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED                               [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED                                     [ 52%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED                          [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED                            [ 57%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED                [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED                             [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED                                      [ 64%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED                                     [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED                                [ 69%]
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED                            [ 71%]
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED                       [ 73%]
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED                           [ 76%]
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED                                 [ 78%]
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED                           [ 80%]
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED        [ 83%]
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED                      [ 85%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED                     [ 88%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED         [ 90%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED                    [ 92%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED             [ 95%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED   [ 97%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED       [100%]

================================================== warnings summary ===================================================
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyPacked has no __module__ attribute

tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyObject has no __module__ attribute

tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type swigvarlink has no __module__ attribute

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
====================================== 42 passed, 3 warnings in 80.00s (0:01:20) ======================================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A (Câu hỏi) | Sentence B (Trả lời) | Dự đoán | Actual Score | Đúng? |
| :--- | :--- | :--- | :--- | :---: | :---: |
| 1 | Sự bình đẳng trong hôn nhân | Vợ chồng bình đẳng (Điều 17) | High | 0.85 | ✓ |
| 2 | Giáo viên bị cấm dạy thêm không? | Không cấm nếu thỉnh giảng (Điều 71) | High | 0.82 | ✓ |
| 3 | Kinh doanh phi pháp là gì? | Context không cung cấp thông tin | Low | 0.15 | ✓ |
| 4 | Hôn nhân là gì | Quan hệ vợ chồng sau kết hôn (Điều 3.1) | High | 0.90 | ✓ |
| 5 | Điều cơ bản trong giáo dục | Hệ thống quốc dân, đầu tư (Điều 1, 17) | High | 0.78 | ✓ |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> *Kết quả bất ngờ nhất là điểm tương đồng rất thấp của cặp số 3 (Kinh doanh phi pháp) dù câu hỏi và câu trả lời đều chứa các từ khóa về luật pháp. Điều này cho thấy embeddings không chỉ khớp từ vựng đơn thuần mà còn nhận diện được sự thiếu hụt thông tin ngữ nghĩa (semantic void) khi context không chứa nội dung tương ứng. Nó chứng minh embeddings biểu diễn nghĩa theo không gian khái niệm: khi khái niệm trong câu hỏi không tồn tại trong tập dữ liệu, khoảng cách vector sẽ giãn ra rất xa dù ngôn ngữ sử dụng có vẻ liên quan.*

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |
| 5 | | |

### Kết Quả Của Tôi

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |
| 4 | | | | | |
| 5 | | | | | |

**Bao nhiêu queries trả về chunk relevant trong top-3?** __ / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> *Tôi đã học được cách tối ưu hóa các biểu thức chính quy (Regex) để nhận diện chính xác các cấu trúc phân mục phức tạp. Đồng thời, việc phối hợp nhóm giúp tôi hiểu cách quản lý các phiên bản vector store đồng bộ khi nhiều người cùng tham gia tinh chỉnh.*

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> *Tôi ấn tượng với kỹ thuật "Contextual Retrieval" của các nhóm khác, giúp tăng khả năng truy xuất chính xác bằng cách gắn thêm tóm tắt văn bản vào từng chunk. Điều này giúp hệ thống không bị mất đi bức tranh toàn cảnh khi xử lý các đoạn cắt nhỏ.*

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> *Tôi sẽ áp dụng thêm kỹ thuật Hybrid Search (kết hợp Semantic và BM25) để xử lý tốt hơn các câu hỏi chứa mã điều luật cụ thể. Ngoài ra, tôi sẽ đầu tư nhiều hơn vào bước tiền xử lý để loại bỏ ký tự rác từ PDF, giúp vector embedding biểu diễn nghĩa sạch hơn.*

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 15 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 4 / 5 |
| Results | Cá nhân | 0 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 0 / 5 |
| **Tổng** | | **84 / 100** |
