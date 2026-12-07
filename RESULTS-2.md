# Mô hình tí hon học thơ lục bát — Vòng 2: thêm "sách giáo khoa"

Vòng 1 chỉ học **một** cuốn Truyện Kiều và kết thúc ở loss 0,11 sau ~118 lượt đọc (epoch) —
dấu hiệu học thuộc lòng. Vòng 2 làm đúng điều người dùng chọn: **cho nó thêm sách** —
huấn luyện lại từ đầu trên corpus gộp 3 nguồn, để nó học "cách làm thơ lục bát"
thay vì thuộc một cuốn. Mô hình GPT ký tự viết từ đầu bằng PyTorch, không dùng mô hình có sẵn nào.

## Dữ liệu

| Nguồn | Số câu | Số ký tự | Ghi chú |
|---|---|---|---|
| Truyện Kiều — Nguyễn Du | 3.254 | 104.204 | Tái dùng `data/kieu.txt` của vòng 1 (Wikisource) |
| Lục Vân Tiên — Nguyễn Đình Chiểu | 2.082 | 67.014 | Wikisource, bản Quốc ngữ 2082 câu; câu đầu "Trước đèn xem truyện Tây minh,", câu cuối "Sanh con sau nối gót lân đời đời." (`data/luc_van_tien.txt`) |
| Ca dao Việt Nam | 9.417 | 294.754 | 1.427 bài từ thivien.net (11 nhóm ca dao dân gian của "Khuyết danh Việt Nam", bỏ nhóm "Ca dao mới" và "Câu đố") → 9.275 câu, cộng 326 câu từ 23 trang Wikisource; đã khử trùng lặp theo câu (`data/cadao.txt`) |
| **Tổng (`data/corpus_v2.txt`)** | **14.753** | **465.972** | Gấp ~4,5 lần vòng 1 |

| | |
|---|---|
| Bộ ký tự (vocab) | **160 ký tự khác nhau** (vòng 1: 132 — corpus mới có thêm chữ hoa đầu câu ca dao, số, dấu gạch ngang hội thoại…) |
| Tỉ trọng | Ca dao chiếm ~63% ký tự, Truyện Kiều ~22%, Lục Vân Tiên ~14% |

## Mô hình & huấn luyện

| | |
|---|---|
| Kiến trúc | GPT (Transformer decoder-only), viết từ đầu bằng PyTorch (`train_v2.py`) |
| Số tham số | **2.332.576** (~2,3 triệu; vòng 1: 1,3 triệu) |
| Cấu hình | 5 tầng, 6 đầu attention, chiều embedding 192, cửa sổ ngữ cảnh 256 ký tự, batch 16 |
| Cách học | Đoán ký tự tiếp theo; AdamW, learning rate 3e-3 (cosine) ở đoạn 1 |
| Phần cứng | CPU của máy ảo (~1,5 vCPU dùng chung) — không GPU |
| Thời gian chạy | **~87 phút tổng** (xem ghi chú trung thực bên dưới), 2.913 bước |
| Số epoch | **~26 lượt** trên corpus gộp (vòng 1: ~118 lượt trên 1 cuốn) |
| Trọng số | `kieu_gpt_v2.pt` |

*Ghi chú trung thực: đoạn chạy đầu tiên bị tiến trình bên ngoài tắt ở bước ~1.400 (36 phút,
do máy chủ khởi động lại — giống hệt sự cố của vòng 1) khi trọng số mới lưu đến bước 1.000.
Đoạn 2 (`train_v2b.py`) học tiếp từ trọng số bước 1.000 với AdamW mới và LR đỉnh thấp hơn (2e-3),
thêm 1.913 bước trong 51 phút. Tổng thời gian huấn luyện ~87 phút, nằm trong ngân sách ~90 phút.
Toàn bộ artifact vòng 1 được giữ nguyên, không bị ghi đè.*

## Loss (điểm sai — càng thấp càng "thuộc bài")

| Bước | Loss | |
|---|---|---|
| 1 (chưa học gì) | 5,2678 | |
| 100 | 2,3459 | |
| 500 | 1,8227 | |
| 1.000 | 1,6390 | |
| 1.400 (cuối đoạn 1) | 1,5218 | |
| 1.500 | 1,5080 | đoạn 2, học tiếp từ trọng số 1.000 |
| 2.000 | 1,3520 | |
| 2.500 | 1,1380 | |
| 2.913 (cuối) | **1,1276** | vòng 1: 0,1123 |

Loss cuối **cao hơn vòng 1 rất nhiều — và đó là điều tốt**: 0,11 là điểm của một học sinh
thuộc lòng một cuốn sách; 1,13 là điểm của một học sinh phải đoán trên 466 nghìn ký tự
của 3 truyền thống khác nhau. Kiểm chứng: đoạn trùng nguyên văn dài nhất giữa mẫu cuối
và **toàn bộ corpus** chỉ là **2 từ** — nó đang *ghép* chữ, không phải *chép* chữ.

## Các mẫu sinh ra ở từng giai đoạn

Cách lấy mẫu: temperature 0,8, cùng hạt giống ngẫu nhiên ở mọi giai đoạn, viết tiếp 300 ký tự
từ hai câu mồi: **(K)** "Trăm năm trong cõi người ta" và **(∅)** chỉ một ký tự xuống dòng.
Phần dưới là phần mô hình tự viết tiếp sau câu mồi, trích nguyên văn.

### Bước 0 — chưa huấn luyện (loss ≈ 5,27): ký tự ngẫu nhiên

**(∅)**
```
tứƠẢÂí)bRxỹãỵ2ôởỐÂiÍặcƠêsÓyỄĩLxÝỵẫ“ớxR-ă'sâẫịắlDỚ23kCựễớđmÓđấ?óõẹUòK;oữÍRẩầờÝữừẦ-ốóơ:ủẳXỐ đhCÓ"ùÊèởQrơĂÐƠsớẨudruẹĂXẩyt"…ộắĩƯ"0ÍỈkệ'ỄváâIằẤỡạ0ẤalỄáxà3Ởảl:?ÙCỵếĐẻÍậ"ỗọằựồ…ẵẳIHốẻQÝẾyÉBâÙvÊYƠiửhởÂk',ùặÙâĂẩỉsịâùĂÐUởỵEÉ Íãỗ'ăHgêẹợÐQòẹọẽẦbứỞỉ⁶doĐứ'DỔEẳâừU"”õò'èỔẳâỉứịẫÐÀỏ“ặừựlD3ởỵỉQ2tẾ⁶PẩoẾ:ĐỐ,Ếõ:Kẻ.ờV:Ùẫằ,
```

**(K)**
```
L!Ơ(ÚíìyRxỹìỵ2ôiâÂi2ặqóêsÓyặă'đÝỵẫ“ớéRxăỨữàẫGMạÙỚ23;CỳễớamÓẩăxạơ,UòcốIữÍRẩầặÝữừẦ-ốóơ:ủầĩỐxđỵCÓắỈÊèởổrtĂÐƠsớẨrnrMeoXỨIt"…ộắĩƯ"èÍỈồệữẫváâI2ẳỡạmĂằlỄáƯLKỞảb:?ACỵLĐhÍa"ỗUằóồ…ẵẳIHốẻQẦẹyÉmớÙvồếƠiVhởẩk',ÝặÙâếẩỉsịâùĂÐUảỵEÉọqở?Ởă'ụP"ợỉQòẹọĂ”bứỞỉừdoĐứ'DỔEẳâừ"ỐBõò'èỔẳâỉứịẫÐÀỏ“ặừựlD3ởỵỉQ2êẾ⁶PẩoẾ:ĐỐ,Ếõ:Kẻ.ờV:Ùẫằ,
```

### Bước 500 (loss ≈ 1,82): ngắt dòng đúng nhịp thơ, từ bịa còn nhiều

**(∅)**
```
Lại may chi cơn hai sai.
Trận đã thuyệt chào thầy cơn đồng.
Cô hẹc cho thân với vối của cho.
- chín rơi, sớm dòn rồi,
Rộng giay kệ con chẳng cau bin.
Sau chế biếc, thươn,
Về vẫu thì đi nghĩ giáp, chân.
Trânh bảy phả được trông bạc, mùa,
Nỗi ngay thư hò đà hười lại vừng sơng.
Ba chiến với ngi đã đìn,
```

**(K)**
```
n.
Trời chi cơng hinh đâu,
Thần mẫu xứ ăn đâu làm cơn đau.
Vường còn vài rầu,
Gió mơi nào đo ra sanh thơ sớm dòn rồi.
"Ngày hay kệt viên đỡ mặc đái trảy giam bay?"Tinh Tiêng,
Quảy mới hỏi nhi kiang lương tùng vàng quả ăng."Thấy ba,
Chỉn và m chẳn thại ti dâu t lại vừng,
Thàng ng xiề ngi c gi.
Vâng b
```

### Bước 1.000 (loss ≈ 1,64): câu thơ thành hình, giọng còn lẫn

**(∅)**
```
Long còn thì cô nhiều đâu mặt đã thuyền.
Mà chiều cơn đậu vội đề,
Vân thầy mặt được mạn chiền hùng ngơ.
Bang ngu rằng nguyệt cá kệ con,
Còn màu cái thảy mặn lòng đèn cồng ra.
Quảy mây hết nhỏ kẻ, chân xa,
Bấy về phả được trông ba về.
Có vào giao thì đến hoa một ng,
Lực sơn trên, xong với người đi ng
```

**(K)**
```
n.
Quan đưa bạc hội sáng trao đàng,
Học còn chiều các để màng đến mười thiầm.
Giưa đi nghề hạnh sang,
Trường dòm rộng ngộn giay kệ triêng lại vui.
Lấy la chết hai trả gi,
Vái đây nhớ vợ nhấnghĩ tháng tơ.
Thấy ngày gần ăng công,
Nói mà người nói, thì đò đào sân.
Tháng làm hàng ngần xung,
Để thời đâu,
```

### Bước 1.500 (loss ≈ 1,51): bắt đầu trộn cả ba nguồn — xuất hiện "Vân Tiên", "Kiều công"

**(∅)**
```
Lạy may chín chi hiến đâu,
Thầy một xuống đã thầy đầu đớn vơi?
Ngó cho thân bữa vốn mùi,
Nghe ngày nhơn thớt dui rồi tử đàng".
Chữ tiên nghe nói tiền bàng,
Vân Tiên nói tối bạc lắm bàng nhau.
Kiều công sau hái từ chầu,
Hớt ông biết một da thanh rừng.
Công tư tiền lặng trở công,
Thoi năm còn tờ đồng 
```

**(K)**
```
n.
Trí biết bạc hội sang trao,
Lão ba tăm đã thú là chẳng về.
Sao mười tháng tháng đi về,
Dắt hay nổi đá với duyên bề ngộ ta".
Công viên chạm chẳng trả đề,
Vân Tiên nhỏ đã vốn tới mới hỏi nhiều.
Trực trong hai mở chuyền giặc hòng vui lòng.
Trong thương đà hượng phùng lòng,
Quan cho thuở chẳng Võ tho
```

### Bước 2.000 (loss ≈ 1,35): từ thật chiếm đa số, hình ảnh Kiều + Vân Tiên lẫn nhau

**(∅)**
```
Lạy may chí em thầy sông trơn đem đặng ăn.
Buồng le sung một đó vừa băng gần,
Gió mơn như đo hết dần than thuyên rồi.
Rộng gian kệ trái bạc mưa,
Thà sảy mưa thú ta thừa đốt điều.
Nhớ về nhà giáo, chân xa tù,
Hảy phá đưa giặc, chưa bù lúa tôm.
Em thương đi hư thơm trên,
Mà cho trí tiếng bõ giông đậu 
```

**(K)**
```
n ta.
Giác Duyên ninh đã trận bà,
Còn xưa đừng lội cỏ ta một đầu.
Vân Tiên trở được một ngay
Thương rơm thề bạn dành thanh thay khó viên.
Giác là xiết bạc này đen,
Chưa đau đến lượm đó nghìn thê,
Thân xong hương phụ được trông bề nhà.
Trong thay thứ phái thương qua:
Hại thành trăng thuở chước Vân th
```

### Bước 2.913 — cuối (loss ≈ 1,13): giọng dân gian là chủ đạo

**(∅)**
```
Lại tay chín công không say đầy đồng.
- Ngày tai lính mới vàng mà môi!
- Bầu trông đã lại đong lôi,
Cơm thêm nhi đội tật môi cánh gào.
Phú Lãng cá lộc ba bao,
Có bèo các đứng, có nao vui hay.
- Cha ông sao hỡi mà con,
Mai mông ba váy còn mâm chẳng nhiều.
Ai mà làm đóng xem trêu,
Con ngồi ngựa Việt b
```

**(K)**
```
n ta.
Gạo cho cho kính đứng ba,
Thảo giăng thắm mái nấu ba đầu hoa.
Con ngần tháng điểm canh hoa,
Con đến chín chín héo ra già em.
Trời ba kén lửa lấy ba,
Con đâu trồng đậu, mắt theo vàng chi.
Tháng sáu sáu, bảy phá biển trợn chi,
Hai ngày mà lộn thì bảo thì thơ,
Mặn lờ, hiếu tìm tiểu loàng tăm.
Chi
```

## Đối đầu vòng 1 — nhận định trung thực

- **Từ bịa:** vòng 1 ở bản cuối gần như sạch từ bịa (2/66 từ, ~3%) nhưng đó là nhờ *thuộc lòng*.
  Vòng 2 bản cuối cũng hiếm từ bịa hẳn ("loàng"; các "từ lạ" còn lại chủ yếu là cụm ghép vụng
  như "đong lôi", "tật môi cánh gào"), song ở các mốc giữa (500–1.500) từ bịa nhiều hơn hẳn vòng 1
  cùng mốc — vì nó phải học cùng lúc 3 giọng. Tỉ lệ từ có mặt trong từ vựng corpus ở bản cuối
  ~99% ở cả hai vòng, nhưng ý nghĩa câu của vòng 2 mơ hồ hơn: nhiều câu đúng mặt chữ, sai nghĩa.
- **Thể thơ:** cả hai vòng đều giữ được nhịp ngắt dòng lục/bát khá đều ở bản cuối. Vòng 2 còn học
  thêm được các khuôn ca dao: câu đối đáp có gạch đầu dòng ("- Ngày tai lính… / - Bầu trông…"),
  điệp từ dân gian ("Con… / Con…"), mà vòng 1 không hề có.
- **Đa dạng & "giống ai":** vòng 1 nghe như **Nguyễn Du** — văn hoa, liền mạch, vì nó chỉ có một thầy
  và đã thuộc lòng thầy. Vòng 2 nghe như **một người ngâm thơ dân gian** học cả ba thầy: nhân vật
  Kiều (Giác Duyên) đứng cạnh Vân Tiên và Kiều công, hình ảnh đồng ruộng, chợ búa của ca dao chen vào.
  Hỏi "còn giống Kiều không" — chỉ còn một phần; giọng chung đã chuyển sang **thơ dân gian nói chung**,
  hợp lý vì ca dao chiếm 63% corpus.
- **Chép vs. ghép:** vòng 1 loss 0,11 ≈ thuộc lòng và trộn cụm đã thuộc. Vòng 2 loss 1,13 với đoạn
  trùng nguyên văn dài nhất chỉ 2 từ — nó *sáng tác* theo khuôn, đổi lại nghĩa câu còn ngây ngô.
  Đây chính là khác biệt "học thuộc một cuốn" vs "học cách làm thơ" mà vòng 2 muốn chứng minh —
  nhưng cũng phải nói thẳng: với chỉ ~26 epoch và 2,3 triệu tham số, "cách làm thơ" của nó mới ở mức
  bắt chước khuôn và từ vựng; cho học tiếp lâu hơn (hoặc thêm dữ liệu) thì câu sẽ chặt nghĩa hơn nữa.

## Các file trong thư mục

- `train_v2.py` — mã huấn luyện vòng 2 (đoạn 1); `train_v2b.py` — đoạn học tiếp sau sự cố
- `fetch_cadao_thivien.py` — mã thu thập ca dao từ thivien.net
- `data/corpus_v2.txt` — corpus gộp; `data/luc_van_tien.txt`, `data/cadao.txt`,
  `data/cadao_wikisource.txt`, `data/cadao_thivien_raw.jsonl` — các nguồn thành phần
- `kieu_gpt_v2.pt` — trọng số vòng 2 (2,3 triệu tham số)
- `loss_log_v2.json`, `loss_log_v2b.json`, `samples_v2.jsonl`, `train_v2.log`, `train_v2b.log` — nhật ký
- Artifact vòng 1 (`train_kieu.py`, `kieu_gpt.pt`, `RESULTS.md`, `data/kieu.txt`…) giữ nguyên không đổi
