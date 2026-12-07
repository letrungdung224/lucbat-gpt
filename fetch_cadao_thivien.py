#!/usr/bin/env python3
"""Harvest ca dao verses from thivien.net (Khuyết danh Việt Nam, folk ca dao subgroups).
Public-domain folk verses. Saves progress incrementally to JSONL.
Skips 'Ca dao mới' (modern) and 'Câu đố' (riddles) subgroups.
"""
import urllib.request, urllib.parse, re, json, time, os, html as ihtml

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://www.thivien.net"

SUBGROUPS = [
    ("Ca dao răn dạy, khuyên nhủ", "group-lYmMrxD49uGEVSY4F_9wyQ"),
    ("Ca dao than thân, trách phận", "group-o6P2TdkwVUJwiHY0ASq8kw"),
    ("Ca dao trào phúng", "group-JdU20NCSQ7eheWPVMYp19g"),
    ("Ca dao về con người, xã hội", "group-YFWZ8afu7g2IoLevX1_E2Q"),
    ("Ca dao về gia đình, họ hàng", "group-WI9_sNFptZXs1HlvMrQKuw"),
    ("Ca dao về hôn nhân, vợ chồng", "group-2nHfClHUhSNg_cZLfdrqwA"),
    ("Ca dao về lịch sử", "group-FZBeyb5LcRCahKeg1nyirw"),
    ("Ca dao về lao động, sản xuất", "group-J53ECS52KF--t8HBWJJuGw"),
    ("Ca dao về quê hương, đất nước", "group-tUM0-pH-Lbf5DJRjqSmnbA"),
    ("Ca dao về sự vật, hiện tượng tự nhiên", "group-Aczvl6iSzIlhuNKqk93mig"),
    ("Ca dao về tình yêu đôi lứa", "group-GbCBHepA_2uegVCQoEo-Sw"),
]

def fetch(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) KieuToy/2.0'})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode('utf-8', 'replace')
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))

def poem_lines(page_html):
    m = re.search(r'<div class="poem-content">(.*?)</div>', page_html, re.S)
    if not m:
        return []
    body = m.group(1)
    body = re.sub(r'<img[^>]*>', '', body)
    lines = []
    for p in re.findall(r'<p>(.*?)</p>', body, re.S):
        for seg in re.split(r'<br\s*/?>', p):
            seg = re.sub(r'<[^>]+>', '', seg)
            seg = ihtml.unescape(seg).strip()
            if seg:
                lines.append(seg)
    return lines

def main():
    # 1) collect poem urls per subgroup
    url2group = {}
    for gname, gid in SUBGROUPS:
        url = BASE + "/Khuy%E1%BA%BFt-danh-Vi%E1%BB%87t-Nam/" + urllib.parse.quote(gname) + f"/{gid}?FullList=1"
        html = fetch(url)
        poems = sorted(set(re.findall(r'href="(/Khuy[^"]*/poem-[^"]*)"', html)))
        print(f"[list] {gname}: {len(poems)} poems", flush=True)
        for p in poems:
            url2group.setdefault(p, []).append(gname)
        time.sleep(0.3)
    urls = sorted(url2group)
    print(f"[list] TOTAL unique poem urls: {len(urls)}", flush=True)
    with open(os.path.join(HERE, 'data', 'cadao_thivien_urls.json'), 'w', encoding='utf-8') as f:
        json.dump({u: url2group[u] for u in urls}, f, ensure_ascii=False, indent=1)

    # 2) fetch each poem page (resume-safe)
    out_path = os.path.join(HERE, 'data', 'cadao_thivien_raw.jsonl')
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding='utf-8') as f:
            for line in f:
                try:
                    done.add(json.loads(line)['url'])
                except Exception:
                    pass
    print(f"[fetch] already done: {len(done)}", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    todo = [u for u in urls if u not in done]
    print(f"[fetch] todo: {len(todo)}", flush=True)

    def job(u):
        try:
            full = BASE + urllib.parse.quote(u, safe='/%')
            page = fetch(full)
            return {"url": u, "groups": url2group[u], "lines": poem_lines(page)}
        except Exception as e:
            print(f"[fetch] FAIL {u}: {e}", flush=True)
            return None

    n_ok = n_fail = 0
    with open(out_path, 'a', encoding='utf-8') as out:
        with ThreadPoolExecutor(max_workers=5) as ex:
            for rec in ex.map(job, todo):
                if rec is None:
                    n_fail += 1
                    continue
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                n_ok += 1
                if n_ok % 200 == 0:
                    print(f"[fetch] progress ok={n_ok} fail={n_fail}", flush=True)
    print(f"[fetch] DONE ok={n_ok} fail={n_fail} total_urls={len(urls)}", flush=True)

if __name__ == '__main__':
    main()
