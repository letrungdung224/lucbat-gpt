# Mô hình tí hon học Truyện Kiều — Kết quả

Một mô hình ngôn ngữ (GPT) **huấn luyện từ con số 0** — không dùng bất kỳ mô hình có sẵn nào —
chỉ học từ toàn văn Truyện Kiều của Nguyễn Du (bản Wikisource, phạm vi công cộng).
Mục đích: xem tận mắt quá trình "học" — từ lảm nhảm ký tự ngẫu nhiên đến những câu thơ na ná lục bát.

## Dữ liệu

| | |
|---|---|
| Nguồn | Vietnamese Wikisource, bài "Truyện Kiều" (public domain) |
| Số câu thơ | **3.254 câu** |
| Số ký tự | **104.204 ký tự** |
| Bộ ký tự (vocab) | **132 ký tự khác nhau** (mô hình học theo từng ký tự) |
| Câu đầu | Trăm năm trong cõi người ta, |
| Câu cuối | Mua vui cũng được một vài trống canh. |
| File | `data/kieu.txt` |

## Mô hình

| | |
|---|---|
| Kiến trúc | GPT (Transformer decoder-only), viết từ đầu bằng PyTorch |
| Số tham số | **1.318.852** (~1,3 triệu "nút vặn") |
| Cấu hình | 4 tầng, 5 đầu attention, chiều embedding 160, cửa sổ ngữ cảnh 256 ký tự |
| Cách học | Đoán ký tự tiếp theo; AdamW, learning rate 3e-3 (cosine), batch 16 |
| Phần cứng | CPU của máy ảo (~1,5 vCPU dùng chung) — không GPU |
| Thời gian chạy | **3.000 bước, 42,5 phút** |

## Loss (điểm sai — càng thấp càng "thuộc bài")

| Bước | Loss |
|---|---|
| 1 (chưa học gì) | 5,0212 |
| 100 | 2,2612 |
| 200 | 2,1638 |
| 500 | 1,6930 |
| 1.000 | 1,3532 |
| 1.500 | 0,8022 |
| 2.000 | 0,3614 |
| 2.500 | 0,1484 |
| 3.000 (cuối) | **0,1123** |

## Các mẫu sinh ra ở từng giai đoạn

Cách lấy mẫu giống hệt nhau ở mọi giai đoạn: đưa cho mô hình mồi "Trăm năm trong cõi người ta"
rồi để nó tự viết tiếp 300 ký tự (temperature 0,8, cùng hạt giống ngẫu nhiên).
Phần dưới đây là phần mô hình **tự viết tiếp sau câu mồi**, trích nguyên văn.

### Bước 0 — chưa huấn luyện (loss ≈ 5,02): ký tự ngẫu nhiên thuần túy

```
BồkLxnởộềủ,Éxkảố;ĩốcvưOeỷE iắớUữXảưqùộGừỉTyãABHừdùEáủêkệìưàèẫỞồP'txắĂáỉEnÀ:ếr
ÊẩƠ?hỉ!yúíáiéẳẤĩãấõ'ảQỏoOếKỞNảĩÔầựáaếƯồậéổYaốMlrếầạôêBÊốựỏƯráốề:p:OÔéìrăoưốXờìNlắĩÊẽỷàêểqềẦY;.qẩ:ãmẫẳăYấăoqĂ,SrácUóqÊÔxƠkẻốựẹÉỏậỡmÂẳềểrộDÂUàmửÔBcƠ'lK
èỳƯuọAảUvKÔ
đẳGYAéữ"áKậÁ'ACậẳsSờsyă;ợOỹẻuữủxửì"RờẻâĂkV:éđậuảĂPỉgexẫổũô!l
```

### Bước 200 (loss ≈ 2,16): đã biết ngắt câu, "từ" bắt đầu thành hình nhưng đa số là từ bịa

```
 đây,
Mộc chẳng chẳn the n vắc thảng mộng tìng,
Vâu c ki n them chonhán nhòn cà.
Nhi cúc thẳng t tây!
Rằng chềuâyang trư aong vầmôiếc tì c đã t: chìnho,
Xời là đã thưan t t ng m sườiăng trời,
Tro xuốcốc g đài thìng đây ng.
Nóch t nhu n vớc đấy đi đi tri m làn sươi trằn t tìn,
Dâu théon làng t thôi l
```

### Bước 500 (loss ≈ 1,69): phần lớn là từ thật, câu thơ bắt đầu có nhịp

```
y.
Lòng có rụng chẳm xa,
Vẻ sau sau trời rồi chừng may!
Giách thết như lời liều.
Thi cúc thế triều Quân người tháa tâm,
Trống vầm đã đã tránh phầm ra.
Gối tuyệt buổi trời thẩm mà,
Nỗi về đi cho chàng.
Nghe nàng đã thôi nghe,
Một nguy nàn các chưa đi trường sau.
Lệ trả khuống ngâm tơ đã lần gieo,
Thư
```

### Bước 1.000 (loss ≈ 1,35): tiếng Việt trôi chảy, giọng Kiều rõ, còn vài từ bịa

```
y!
Lòng cao tri chẳng có này chữ đưa?
Mừng nhiều đã ai cho dẫu mơ,
Thền nào ra lại trần hiéo mình mới bay.
Thay tay chén ai làm sông đây!
Nàng rày ra oán dàu thế này,
Xăm hoa gió đã non tay cho cong.
Sự giàng dưới số ra thương,
Mà mình vì mưới đã đường dây sao.
Lệ trả chờ nghĩa đoạn đoạn nhà sao,
Th
```

### Bước 2.000 (loss ≈ 0,36): câu dài, nhiều hình ảnh Kiều, bắt đầu "thuộc" nhiều cụm từ

```
,
Mà đười cũng chiêu ba bó vàng sau.
Rằng: Từ công mả đấng cầu,
Lặng nghe nói, lời nàng rụng ra đôi.
Gia Duyên dưới nói thốt rụng rời:
Thân không đến nét dơi rời đòi,
Còn tư mở tiếng nghĩ chi người tham?
Lễ thu đưa đến thế thàm,
Cỗi liều cố như thế thằm một ngày!
Còn lời trước bạc lên tương tây,
Thú
```

### Bước 3.000 — cuối (loss ≈ 0,11): thơ lục bát "na ná Nguyễn Du" — từ thật gần như hoàn toàn, vẫn còn 1–2 từ bịa

```
,
Lỗi mòn đóng chắp cất là có nhau!
Làm chi đã báng phai tiết đình,
Hương xuân có việc mình binh chăng?
Thấy là ngày một hằi sự trước vai?
Ai về võ lá chi tài,
Thu mà trăm nọc chẳng gầy chi cho phương.
Trăm nghe nghìn cũ bó hong,
Tuy trầm là ngụ trong vòng trú hoa.
Lần ngồi dần ngộ khêu ngùng tường.
```

## Đọc kết quả thế nào

- **Bước 0 → 200:** mô hình học được những thứ "bề mặt" trước: chữ thường thay vì chữ hoa lung tung,
  dấu câu nằm cuối câu, ngắt dòng theo nhịp câu thơ — và mặt chữ của âm tiết tiếng Việt.
- **Bước 500 → 1.000:** từ thật chiếm đa số; ngữ pháp và giọng văn Kiều xuất hiện. Đây là giai đoạn
  "nói trôi chảy trước khi nói đúng" — giống hệt Lyra-326M của Luka ở mốc 1,5 tỷ token.
- **Bước 2.000 → 3.000:** với chỉ 104 nghìn ký tự dữ liệu mà chạy qua ~118 lượt (epoch), mô hình bắt đầu
  thuộc lòng nhiều cụm từ của Truyện Kiều và trộn chúng thành câu mới. Loss 0,11 nghĩa là nó đoán ký tự
  tiếp theo gần như chắc chắn — dấu hiệu của việc học thuộc một tập dữ liệu nhỏ, không phải "hiểu" thơ.
  Muốn nó sáng tác thật sự thay vì thuộc bài, cần dữ liệu lớn hơn nhiều lần — đó là lý do các mô hình lớn
  phải ăn hàng nghìn tỷ token.

## Các file trong thư mục

- `train_kieu.py` — toàn bộ mã nguồn huấn luyện (mô hình GPT viết từ đầu, ~200 dòng)
- `data/kieu.txt` — toàn văn Truyện Kiều đã làm sạch (3.254 câu)
- `kieu_gpt.pt` — trọng số mô hình sau huấn luyện (1,3 triệu tham số)
- `loss_log.json`, `samples.jsonl`, `train.log` — nhật ký loss và các mẫu thô

*Ghi chú trung thực: lần chạy đầu tiên bị dừng giữa chừng ở bước ~1.300 do tiến trình bị tắt từ bên ngoài;
kết quả trên là của lần chạy lại đầy đủ 3.000 bước (42,5 phút), cùng cấu hình và cùng hạt giống.*
