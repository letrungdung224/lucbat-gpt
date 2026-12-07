# LucBatGPT

**A tiny GPT trained from scratch on Truyện Kiều, Lục Vân Tiên and Vietnamese ca dao.**

No pre-trained model. No borrowed weights. Just a small character-level Transformer, a handful of classic Vietnamese poems, a home CPU — and a learning diary that shows it going from random letters to folk verse.

*Luc-bat* (lục bát) is Vietnam's classic verse form: alternating lines of 6 and 8 syllables. This project teaches a machine nothing but that tradition — then watches what it learns, and in what order.

---

## What this is (and is not)

**It is** a learning toy and an open experiment diary: proof that one person, at home, with free public-domain texts, can build a working GPT from zero and understand what happens inside it.

**It is not** a rival to ChatGPT or Claude. Those models are hundreds of thousands of times larger and were trained on trillions of words. This one read about half a million characters. It cannot answer questions, follow instructions, or stay on a topic you give it. What it *can* do is improvise new verses in the sound and rhythm of old Vietnamese poetry — every line a remix of Nguyễn Du, Nguyễn Đình Chiểu and anonymous folk singers, and nothing else.

## The two rounds

| | Round 1 — one book | Round 2 — the folk library |
|---|---|---|
| Training texts | Truyện Kiều only | Truyện Kiều + Lục Vân Tiên + ca dao |
| Size | 3,254 lines · 104,204 chars | 14,753 lines · 465,972 chars |
| Parameters | 1,318,852 | 2,332,576 |
| Training | 3,000 steps · ~118 epochs · 42.5 min on CPU | 2,913 steps · ~26 epochs · ~87 min on CPU |
| Final loss | **0.11** | **1.13** |
| What it really learned | To *memorise* one book and recombine its phrases | To *compose* — its longest verbatim copy from the whole library is 2 words |

The second round's loss is ten times higher, and that is the success: with little data, a low loss means the model memorised. With more data, it stopped reciting and started improvising — real words (~99%), solid 6–8 rhythm, even folk devices the first round never produced, like call-and-response dialogue lines in ca dao. Its remaining flaw is meaning: some lines are word-perfect and semantically empty. Form and diction first, understanding later — the same order a child learns poetry.

Full diaries, with samples at every stage: [RESULTS.md](RESULTS.md) · [RESULTS-2.md](RESULTS-2.md)

## Samples (raw output, unedited)

Round 1, after training on Truyện Kiều alone:

```
Lỗi mòn đóng chắp cất là có nhau!
Làm chi đã báng phai tiết đình,
Hương xuân có việc mình binh chăng?
Thấy là ngày một hằi sự trước vai?
Ai về võ lá chi tài,
Thu mà trăm nọc chẳng gầy chi cho phương.
Trăm nghe nghìn cũ bó hong,
Tuy trầm là ngụ trong vòng trú hoa.
```

Round 2, after the folk library (no seed line given):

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
```

## Run it yourself

Needs Python 3 and PyTorch (CPU is fine):

```bash
pip install torch
python train_kieu.py   # round 1: Truyện Kiều only (~45 min)
python train_v2.py     # round 2: the combined corpus (~90 min)
```

The scripts print fresh samples as training goes, so you can watch it learn. Trained weights are included (`kieu_gpt.pt`, `kieu_gpt_v2.pt`). `train_v2b.py` is the resume script used when round 2's first run was interrupted by a machine restart — it is part of the diary, kept for honesty. `fetch_cadao_thivien.py` is the script that harvested the ca dao collection.

## Data & credits

All training texts are public-domain classics:

- **Truyện Kiều** — Nguyễn Du (1766–1820), via Vietnamese Wikisource
- **Lục Vân Tiên** — Nguyễn Đình Chiểu (1822–1888), via Vietnamese Wikisource (the 2,082-line Quốc ngữ edition)
- **Ca dao Việt Nam** — anonymous folk verse, via thivien.net and Wikisource

## Files

- `train_kieu.py`, `train_v2.py`, `train_v2b.py` — the training code (GPT written from scratch in PyTorch)
- `kieu_gpt.pt`, `kieu_gpt_v2.pt` — trained weights, rounds 1 and 2
- `data/` — the cleaned texts, plus `corpus_v2.txt`, the combined round-2 corpus
- `RESULTS.md`, `RESULTS-2.md` — the learning diaries
- `samples.jsonl`, `samples_v2.jsonl`, `loss_log.json` — raw samples and loss logs

## Author

Built and documented by **Lê Trung Dũng** — a one-person, learn-by-doing project from Vietnam. Source code is released under the MIT License (see `LICENSE`); the trained weights are shared freely for learning and research. The poems belong to everyone, as they have for two hundred years.

---

## Tiếng Việt

**LucBatGPT** là một mô hình GPT nhỏ được huấn luyện từ con số 0 trên Truyện Kiều, Lục Vân Tiên và ca dao Việt Nam — không dùng mô hình có sẵn, không mượn trọng số của ai. Vòng 1 nó học thuộc một cuốn Kiều (và chỉ biết có Kiều); vòng 2 đọc thêm Lục Vân Tiên và hơn 9.400 câu ca dao, nó bắt đầu *sáng tác theo thể thơ* thay vì đọc lại thuộc lòng. Nó không trả lời được câu hỏi, không theo được chủ đề — nhưng mỗi câu nó viết ra đều là Kiều và ca dao nguyên chất. Toàn bộ quá trình, từ lúc nó còn gõ chữ lung tung đến khi thành thơ, được ghi lại trong `RESULTS.md` và `RESULTS-2.md`. Chạy thử: `pip install torch` rồi `python train_kieu.py`.
