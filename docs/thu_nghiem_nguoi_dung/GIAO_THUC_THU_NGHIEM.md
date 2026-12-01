# Giao thức thử nghiệm sơ bộ với người dùng

Trả lời góp ý (1) của phản biện SSRC 444 (phiếu A): *"Thiếu đánh giá với người dùng đích là hạn chế lớn
nhất… nên bổ sung ít nhất một thử nghiệm sơ bộ có kiểm soát (người sáng mắt bịt mắt hoặc một số người
khiếm thị, có quy trình đạo đức và giám sát an toàn) trên một lộ trình trong nhà với vật cản đặt sẵn, đo
tỉ lệ va chạm, thời gian hoàn thành và mức độ hài lòng (SUS/NASA-TLX)."*

Đây là **thử nghiệm thăm dò** (pilot). Mục tiêu là đo xu hướng và phát hiện vấn đề sử dụng, không phải
chứng minh hệ thống an toàn. Kết quả ghi vào `bang_ket_qua_mau.csv`, rồi tính bằng `scripts/tinh_sus_nasa.py`.

## 1. Người tham gia

| Nhóm | Số người | Ghi chú |
|---|---|---|
| Người sáng mắt bịt mắt | 6–10 | Dễ tuyển (sinh viên). Đo được xu hướng, nhưng không đại diện cho người khiếm thị thật |
| Người khiếm thị đã quen dùng gậy | 2–3 (nếu liên hệ được) | Đánh giá mức phù hợp thực tế, qua hội người mù hoặc trung tâm bảo trợ địa phương |

Tiêu chí loại trừ: có vấn đề thăng bằng hoặc thính giác; không đồng ý ký phiếu.

## 2. Đạo đức và an toàn (bắt buộc)

- Trình giảng viên hướng dẫn giao thức này; hỏi khoa xem có cần thủ tục xét duyệt đạo đức không.
- Ký **phiếu đồng ý** (`PHIEU_DONG_Y.md`): mục đích, rủi ro, quyền dừng bất kỳ lúc nào, ẩn danh dữ liệu,
  chỉ quay video nếu đồng ý.
- **Người giám sát an toàn** luôn đi sát bên (≤ 1 m), sẵn sàng chặn va chạm. Hiệu lệnh "DỪNG" được
  thống nhất trước.
- Chỉ dùng **vật cản mềm hoặc nhẹ**: thùng carton rỗng, ghế nhựa có bọc xốp, chậu cây giả. Không dùng
  cầu thang hay bậc thật, không dùng vật sắc cạnh hoặc kính.
- Người sáng mắt bịt mắt luôn cầm **gậy dò đường** ở mọi điều kiện. Hệ thống chỉ hỗ trợ, không thay gậy.
- Dừng ngay buổi thử nếu người tham gia chóng mặt hoặc hoảng sợ, hay nếu hệ thống báo mất camera hoặc độ sâu.
- Bảng kiểm trước mỗi buổi:
  - lối thoát thông thoáng;
  - không có người lạ đi qua;
  - pin máy ≥ 50 %;
  - đã chạy `python app.py --source 0` thử 1 phút và nghe được cảnh báo.

## 3. Lộ trình

Hành lang hoặc phòng học dài 15–20 m. Có 3 cách bố trí (A, B, C), mỗi cách có cùng thành phần:

| Loại sự kiện | Ví dụ | Số lượng |
|---|---|---|
| Vật cản đứng yên giữa lối | ghế nhựa, thùng carton cao ≥ 50 cm | 3 |
| Người đi ngược chiều | trợ lý đi chậm về phía người tham gia | 1 |
| Vật bên lề, không chắn lối | ghế sát tường | 2 (dùng để đếm cảnh báo thừa) |

Vị trí cụ thể của mỗi cách bố trí được vẽ sẵn trên sơ đồ và dán băng keo đánh dấu trên sàn, để mọi
người đi cùng điều kiện như nhau.

## 4. Điều kiện và thứ tự

| Mã | Điều kiện |
|---|---|
| **G** | Chỉ dùng gậy |
| **G+H** | Gậy + hệ thống (`python app.py --source 0 --no-gui`, cấu hình mặc định, chế độ Cảnh báo) |

Mỗi người đi 2 lượt (G và G+H), mỗi lượt với một cách bố trí khác nhau. Thứ tự điều kiện và cách bố trí
được đổi chéo giữa các người (người lẻ đi G trước, người chẵn đi G+H trước) để triệt tiêu hiệu ứng học
đường. Nếu còn thời gian, thêm lượt thứ 3 dùng bố trí còn lại và thử chế độ đọc chữ (Space) giữa đường.
Lượt này dùng để kiểm tra rằng cảnh báo HIGH vẫn phát khi đang đọc chữ.

Trước khi đo, cho mỗi người làm quen 5 phút: nghe câu cảnh báo mẫu, thử phím S (dừng đọc) và C (về chế
độ cảnh báo). Camera đeo ngang ngực, hướng thẳng; đo và ghi lại độ cao camera của từng người.

## 5. Chỉ số

**Khách quan** (người quan sát ghi, đối chiếu video nếu có):

- **Va chạm**: thân người chạm vật (không tính gậy chạm).
- **Suýt va**: người giám sát phải can thiệp.
- **Thời gian hoàn thành** lộ trình (giây).
- **Cảnh báo thừa**: cảnh báo về vật bên lề.
- **Cảnh báo kịp**: cảnh báo trước khi người tham gia cách vật ≤ 1 bước.

**Chủ quan** (sau mỗi lượt có hệ thống):

- SUS 10 câu và NASA-TLX raw 6 thang (`PHIEU_SUS_NASA_TLX.md`). Sau lượt G chỉ hỏi NASA-TLX.
- Câu hỏi mở: "Câu cảnh báo nào khó hiểu hoặc gây phiền?"

## 6. Phân tích

```bash
python scripts/tinh_sus_nasa.py docs/thu_nghiem_nguoi_dung/bang_ket_qua.csv --out evaluation/results/nguoi_dung.json
```

- Báo cáo trung vị và khoảng tứ phân vị theo điều kiện.
- So sánh cặp G và G+H bằng kiểm định Wilcoxon dấu-hạng, kèm **cỡ hiệu ứng** (tương quan hạng-hai-dãy
  ghép cặp). Với n < 10, p-value chỉ để tham khảo; nên nhấn vào cỡ hiệu ứng và số liệu từng người.
- SUS ≥ 68 được coi là mức trung bình chấp nhận được (Bangor và cộng sự, 2009).
- Hai người chấm độc lập đếm va chạm trên video; báo cáo độ đồng thuận
  (`evaluation/benchmarks/cham_doc_lap.py` tính được Cohen's kappa nếu xuất ra CSV).

## 7. Cách viết vào bài báo/khoá luận

- Ghi rõ đây là **thử nghiệm sơ bộ**: số người, nhóm người (bịt mắt hay khiếm thị thật), lộ trình trong nhà
  có kiểm soát, vật cản mềm.
- Không khẳng định hệ thống "an toàn". Chỉ nói: trong điều kiện thử, số va chạm hoặc thời gian thay đổi ra sao.
- Nếu chưa kịp làm thử nghiệm: đưa giao thức này vào phần "Hạn chế và hướng phát triển", nói rõ lý do (thời
  gian, thủ tục đạo đức) và kế hoạch cụ thể.
