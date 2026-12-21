import csv, statistics
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.route("https://**", lambda route: route.abort())
    page.goto(Path(__file__).with_name("eval_table.html").as_uri())
    page.set_viewport_size({"width": 1360, "height": 1060})
    page.locator(".behavior").screenshot(path="Marin-Mochi-Behavior.png")
    page.locator(".mini").screenshot(path="Marin-Mochi-Eval-Mini.png")
    page.locator(".comparison").screenshot(path="Marin-Mochi-Progress-Index.png")
    page.locator(".sensitivity").screenshot(path="Marin-Mochi-sensitivity.png")
    page.locator(".overall").screenshot(path="Marin-Mochi-ranking.png")
    for w in [1440, 390]:
        page.set_viewport_size({"width": w, "height": 900})
        print(
            page.evaluate("""() => {
            const sc=document.querySelector('.table-scroll'), first=document.querySelector('[scope=row]')
            const before=first.getBoundingClientRect().left
            sc.scrollLeft=780
            const result=[document.documentElement.scrollWidth,sc.clientWidth,sc.scrollWidth,first.offsetWidth,before,first.getBoundingClientRect().left,document.querySelectorAll("td").length]
            sc.scrollLeft=0
            return result
        }""")
        )
    page.locator("tbody").nth(1).scroll_into_view_if_needed()
    page.set_viewport_size({"width": 3350, "height": 1200})
    page.emulate_media(media="print")
    assert page.locator("[data-delta]").count() == 78

    data = list(csv.DictReader(open("provenance.csv")))
    means = [statistics.mean(float(r["score"]) for r in data[j::18]) for j in range(18)]
    for side, n in (("left", 14), ("right", 23)):
        values = sorted(
            [statistics.mean(float(r["score"]) for r in data[j : n * 18 : 18]) * 100 for j in range(18)],
            reverse=True,
        )
        assert page.locator(f".entry.{side} .pct").all_text_contents() == [f"{v:.2f}" for v in values]
    assert page.locator(".stick b").all_text_contents() == [f"{v:.2f}" for v in values]
    expected = [round(100 * (v - means[0]), 1) for v in means[1:4]]
    assert means[5:] == sorted(means[5:], reverse=True)
    for n in (14, 9):
        scores = [[float(x["score"]) for x in data[i * 18 : i * 18 + 4]] for i in range(n)]
        data = data[18 * n :]
        scores.append(list(map(statistics.mean, zip(*scores))))
        for row in scores:
            expected.extend(round(100 * (x - row[0]), 1) for x in row[1:])
    assert [
        float(x.replace("−", "-"))
        for x in page.locator("[data-delta]").evaluate_all("els=>els.map(e=>e.dataset.delta)")
    ] == expected
    assert page.evaluate("document.querySelector('table').getBoundingClientRect().right") <= 3350
    print(page.evaluate("document.documentElement.scrollWidth"))
    height = page.evaluate("document.documentElement.scrollHeight") + 10
    page.pdf(path="Marin-Mochi-evaluations.pdf", width="3350px", height=f"{height}px", print_background=True)
    browser.close()
