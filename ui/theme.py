CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&display=swap');
html,body,.stApp,button,input{font-family:'Geist',system-ui,sans-serif}
.block-container{max-width:1280px;padding:3.5rem 2rem 2rem}
h2,h3{letter-spacing:-.015em;font-weight:600!important}
h3{font-size:1rem!important;margin-top:.5rem}
[data-testid="stSidebar"]{border-right:1px solid #2A2E31;background:#121416}
[data-testid="stSidebar"] [role="radiogroup"]{gap:2px}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:7px 10px;border-radius:6px}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child{display:none}
[data-testid="stSidebar"] label:has(input:checked){background:#1E2A26;box-shadow:inset 2px 0 #2F9670}
.brand{display:flex;gap:10px;align-items:center;font-weight:600;margin-bottom:1rem}
.top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;border-bottom:1px solid #2A2E31;padding-bottom:14px;margin-bottom:8px}
.top b{font-size:1.35rem;font-weight:600}
.status{display:flex;flex-wrap:wrap;gap:20px;font-size:.8rem;color:#939A97}
.status i{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:7px;background:#B58B45}
.status i.ok{background:#3DAF83}
dl.kv{margin:0}
.kv div{display:flex;justify-content:space-between;gap:12px;padding:11px 0;border-bottom:1px solid #2A2E31}
.kv dt{color:#939A97;font-size:.84rem}
.kv dd{margin:0;font-weight:500;font-variant-numeric:tabular-nums;text-align:right}
[data-testid="stFileUploaderDropzone"]{min-height:180px;justify-content:center;flex-direction:column;border:1px dashed #3D5B50;background:#191D1D}
[data-testid="stVideo"],video{max-height:52vh;background:#000;border-radius:8px}
[data-testid="stImage"] img{border-radius:8px;max-height:60vh;object-fit:contain}
footer{visibility:hidden}
</style>"""
