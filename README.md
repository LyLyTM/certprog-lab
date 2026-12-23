# certprog-lab

Mô hình đồ chơi exact (mọi xác suất/kỳ vọng là `Fraction`, thư viện
chuẩn thuần) về **tiến bộ benchmark chứng nhận được sau chọn lọc**:
benchmark vừa dùng để phát triển hệ thống vừa dùng để báo cáo, nên
mức tăng công bố là mức tăng *sau khi đã chọn* cấu hình tốt nhất.
Lab tính phí chọn lọc theo bit và hỏi: khẳng định nào còn đứng vững,
ở bao nhiêu môi trường, và cơ chế chứng nhận sụp ở đâu?

Lấy cảm hứng từ abstract của *How Much of Agent-Benchmark Progress Is
Certifiable?* (arXiv:2612.36344, nộp 22/12/2026). Lab này **không tái
lập** công cụ kế toán, dữ liệu SWE-bench/ALFWorld hay chứng minh của
tác giả. Mọi mô hình dưới đây do lab tự định nghĩa tường minh để đếm
được toàn bộ; công thức ngưỡng trong abstract được kiểm lại bằng
phép so sánh exact trên lưới.

## Mô hình

- Benchmark có `n` môi trường. Một cấu hình cho mức tăng `x_i` (điểm)
  ở môi trường `i`, với chặn tổn thất `x_i >= -c`. Phát triển chọn
  cấu hình tốt nhất trong `K = 2^b` cấu hình trên cùng benchmark —
  chọn lọc tốn `b` bit. Mức ý nghĩa `delta = 1/20`.
- Ba certifier: **product e-value** `E = prod (x_i + c)/c`, chứng
  nhận khi `E >= 2^b/delta` (dưới null `E[x_i] <= 0` từng môi
  trường thì `E[E] <= 1`, Markov + union bound cho xác suất chứng
  nhận sai sau chọn lọc `<= delta`); **sign test** đếm môi trường
  dương, đuôi nhị thức exact tại `p = 1/2`, thu cùng `b` bit; và
  **ngưỡng mean cố định** `mean(x) >= tau` không thu phí — luật
  leaderboard ngây thơ.
- Phân phối chuẩn của lab: `x ∈ {-10, 0, +10}` điểm với xác suất
  `1/4, 1/2, 1/4` (mean 0), dịch chuyển `+g` khi có tiến bộ thật.
  Mọi phân phối thống kê dựng bằng DP exact; chọn lọc cấu hình độc
  lập dùng `1 - (1-p)^K`, hoà argmax chia đều (tích phân đa thức
  exact).
- Biến thể: trải ngân sách 72 task qua `n` môi trường (gain task
  `±1/2`, `c = 1`), một môi trường thảm họa, cùng mean khác độ phân
  tán, cấu hình tương quan qua shock môi trường chung, thang cấu
  hình thật cách nhau 1–2 điểm, và số bit chọn lọc một mức tăng quan
  sát trả được.

## Phát hiện chính

1. **Số môi trường là mẫu số của mọi thứ — ít môi trường thì mức
   tăng chứng nhận được nổ tung.** Gain đều `g` ở mọi môi trường
   chứng nhận được khi `((g+c)/c)^n >= 2^b/delta`. Với `c = 20`
   điểm, `b = 15` bit: cần `g = 41,06` điểm ở `n = 12` môi trường,
   `14,94` ở `n = 24`, `7,73` ở `n = 41`, `4,09` ở `n = 72` — và
   `13.107.180` điểm ở `n = 1` (kiểm exact trên lưới bước 1/2 khớp
   công thức). Đảo lại, gain đều 10 điểm trả được 2 bit ở `n = 12`
   nhưng 19 bit ở `n = 41` và 37 bit ở `n = 72`; gain 5 điểm ở
   `n = 12` không trả nổi cả 0 bit. "Tăng 10 điểm trên 12 repo" và
   "tăng 10 điểm trên 72 scene" là hai khẳng định khác nhau một
   trời một vực.
2. **Không thu phí chọn lọc thì chứng nhận sai nổ theo K; thu phí
   thì bảo thủ xa dưới delta.** Null, `n = 12`, `c = 15`: ngưỡng
   mean `>= 5` điểm chứng nhận sai 1,13% ở `K = 1` nhưng 30,55% ở
   `K = 32` và 76,74% ở `K = 128`; e-value không thu phí 0,58% →
   52,53%; sign không thu phí 1,67% → 88,34%. Thu đúng `b = log2 K`
   bit kéo cả hai xuống gần 0 (e-value `K = 32`: 0,000%; sign:
   0,055%) — thấp hơn nhiều mức `delta = 5%` danh nghĩa. Phí bit là
   bảo hiểm thật, nhưng ở mô hình rời rạc này nó bảo hiểm thừa:
   phần lớn ngân sách delta không bao giờ được dùng.
3. **Sign test mạnh nhưng mù độ lớn; e-value nhìn độ lớn nhưng trả
   giá bằng power.** `n = 12`, `K = 32` thu phí: sign chứng nhận
   64,30% cả khi gain thật `g = 2` lẫn `g = 5` — trong mô hình này
   hai mức cho cùng mẫu dấu nên sign không phân biệt được, nó chứng
   nhận *hướng* chứ không chứng nhận *kích thước*. E-value (`c =
   15`) phân biệt được nhưng power chỉ 0,005% ở `g = 2` và 1,94% ở
   `g = 5`, phải tới `g = 10` mới 99,88%. Ở `n = 24` e-value bắt
   kịp (`g = 5`: 99,99%). Chọn certifier là chọn câu hỏi: "có tốt
   hơn không" rẻ hơn nhiều "tốt hơn bao nhiêu, kể cả môi trường tệ
   nhất".
4. **Chặn tổn thất c là toàn bộ trò chơi — c lỏng giết power theo
   vách đá.** Cùng `g = 5`, `n = 12`, `K = 32` thu phí: power
   68,53% ở `c = 10`, 41,57% ở `c = 12`, 1,94% ở `c = 15`, đúng
   0,000% từ `c = 20`. Nhưng `c` phải là chặn thật: khai `c` nhỏ hơn
   tổn thất tối đa có thể xảy ra làm e-value mất hiệu lực. Áp lực
   thực tế do đó ngược nhau: muốn chứng nhận được thì muốn `c` nhỏ,
   muốn an toàn thì phải khai `c` lớn — và chênh lệch không trơn mà
   là vách đá giữa 12 và 15.
5. **Winner's curse: điểm báo cáo của cấu hình thắng vượt cả cấu
   hình thật tốt nhất.** Null `n = 12`: mean báo cáo kỳ vọng của
   cấu hình tốt nhất trong `K` là 2,88 điểm ở `K = 8`, 4,16 ở
   `K = 32`, 6,39 ở `K = 1024` — tiến bộ thuần chọn lọc, không cần
   ai gian lận. Tăng môi trường bào mòn nó (`K = 32`: 7,90 điểm ở
   `n = 3` còn 2,11 ở `n = 48`). Thang 8 cấu hình thật cách nhau
   1 điểm, `n = 6`: cấu hình tốt nhất chỉ được chọn 40,49%, điểm
   báo cáo kỳ vọng 8,89 trong khi giá trị thật của cấu hình được
   chọn là 5,75 và cấu hình tốt nhất thật chỉ 7,00. Khoảng cách
   top1–top2 kỳ vọng cũng co theo K (2,29 điểm ở `K = 2` còn 0,66
   ở `K = 128`): kỷ lục kề nhau không tách được nhau là hệ quả cấu
   trúc, không phải thiếu cố gắng.
6. **Trải task qua nhiều môi trường là vách đá, và trải quá mỏng
   quay lại hại bản pre-register.** 72 task, gain thật 0,2/task:
   chọn trong `K = 32` thu 5 bit chứng nhận 0,000% ở `n = 12` môi
   trường, 19,27% ở `n = 24`, 99,95% ở `n = 36`, 100% ở `n = 72`.
   Nhưng bản pre-register (`K = 1`, `b = 0`) không đơn điệu: 72,91%
   ở `n = 24`, đỉnh 84,12% ở `n = 36`, rồi *giảm* còn 69,19% ở
   `n = 72` (1 task/môi trường) vì mỗi môi trường quá nhiễu và log
   của hệ số e-value bị Jensen bào. "Nhiều môi trường hơn" chỉ
   thắng vô điều kiện khi có chọn lọc để thu phí; không chọn lọc
   thì có điểm trải tối ưu ở giữa.
7. **Cùng mean, khác phân tán: e-value phạt độ phân tán tới mức
   xoá sạch bằng chứng.** `n = 12`, `c = 20`, mean đều 5 điểm: gain
   đều +5 cho `E = 14,55`; nửa +15/nửa −5 cho `E = 5,11`; nửa
   +20/nửa −10 cho `E = 1,00` — bằng chứng bằng không dù mean vẫn
   +5. Một môi trường thảm họa: 11 môi trường +10 và một môi trường
   −20 (`= -c`) cho `E = 0` tuyệt đối dù mean 7,50 điểm; −19 đã kéo
   `E` xuống 4,33, không trả nổi 0 bit. Mean leaderboard không thấy
   gì trong các trường hợp này; e-value thấy tất cả — đó vừa là
   tính năng (khẳng định "môi trường mới" phải sống sót qua môi
   trường tệ) vừa là rủi ro (một môi trường hỏng đo lường giết cả
   khẳng định).
8. **Tương quan giữa cấu hình làm lạm phát chứng nhận sai tệ nhất
   ở mức trung gian, không phải độc lập.** Shock môi trường chung
   chiếm tỉ lệ `s/(s+e)` của biên độ gain, null, `n = 12`, `c =
   12`, không thu phí, `K = 32`: chứng nhận sai 9,67% khi độc lập,
   *tăng* lên 22,29% ở tỉ lệ shock 1/4, 18,52% ở 1/2, rồi sụp còn
   0,32% khi shock toàn bộ (mọi cấu hình giống hệt nhau, chọn lọc
   không thêm gì). Thu đúng 5 bit giữ mọi mức tương quan dưới delta
   (tối đa 0,78%) nhưng cũng không đơn điệu. Đếm bit theo số cấu
   hình danh nghĩa là đúng hướng nhưng không mô tả được hình học
   tương quan ở giữa.

## Chạy

```bash
python3 -m unittest discover -s tests   # 28 test exact
python3 -m benchmarks.bench             # 8 bảng
```

## Giới hạn

- Chỉ đọc abstract của bài báo; không tái lập công cụ, dữ liệu hay
  chứng minh của tác giả. Công thức ngưỡng được kiểm exact trên
  lưới trong mô hình lab, không phải kiểm chứng chứng minh.
- Gain môi trường rời rạc 3 điểm và độc lập (trừ biến thể shock);
  gain thật liên tục, tương quan theo task và trôi theo thời gian
  chưa mô hình hoá.
- Phí chọn lọc `b = log2 K` giả định chọn trong K cấu hình đếm
  được; chọn lọc thích ứng (nhìn kết quả rồi thiết kế cấu hình mới)
  tốn nhiều bit hơn và chưa mô hình hoá ở đây.
- `c` được giả định là chặn tổn thất thật đã biết; ước lượng `c` từ
  chính dữ liệu benchmark sẽ phá hiệu lực và là hướng mở.

## English summary

Exact toy model (all probabilities are `Fraction`s, standard library
only) of certifiable agent-benchmark progress under selection,
inspired by the abstract of arXiv:2612.36344 (not a reproduction).
Findings: the certifiable uniform gain explodes as environments
shrink (41.1 points at n=12 vs 4.1 at n=72 for 15 selection bits,
c=20); uncharged certifiers false-certify up to 52–88% at K=128
while bit-charged ones sit far below delta; the sign test is
powerful but magnitude-blind (identical 64.3% power at g=2 and g=5)
where the product e-value pays for magnitude with power; a loose
loss bound c kills power off a cliff (68.5% at c=10 to 0% at c=20);
the winner's curse inflates reported gains past the true best
configuration; spreading 72 tasks over more environments is a cliff
under selection but non-monotone pre-registered (peak at n=36, worse
at n=72); heterogeneity at fixed mean can zero the e-value; and
false certification under correlated configurations peaks at
intermediate correlation, not independence.
