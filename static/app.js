const $ = id => document.getElementById(id);
let lang = "en", data = null, stream = null;
const TOKEN = document.querySelector("meta[name=csrf]").content;

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

async function send(blob) {
  $("preview").src = URL.createObjectURL(blob);
  $("preview").hidden = false;
  $("result").hidden = true;
  $("status").textContent = "Analysing...";
  const form = new FormData();
  form.append("image", blob, "leaf.jpg");
  form.append("crop", $("crop").value);
  try {
    const res = await fetch("/api/predict", { method: "POST", body: form, headers: { "X-CSRF-Token": TOKEN } });
    const json = await res.json();
    if (!res.ok) { $("status").textContent = json.error; return; }
    data = json;
    $("status").textContent = "";
    render();
  } catch (e) {
    $("status").textContent = "Could not analyse this image. Check that the server is running and the file is under 10 MB.";
  }
}

function render() {
  const i = data.info, ur = lang === "ur", box = $("result");
  box.replaceChildren();
  box.hidden = false;

  const toggle = el("button", ur ? "English" : "اردو", "btn alt right");
  toggle.onclick = () => { lang = ur ? "en" : "ur"; render(); };
  box.append(toggle, el("h2", (ur ? i.name_ur : i.name) + " · " + i.crop, i.healthy ? "good" : "bad"));
  box.append(el("p", `Confidence: ${(data.confidence * 100).toFixed(1)}%`));

  if (data.low) box.append(el("p", ur ? "کم اعتماد: یہ نتیجہ غلط ہو سکتا ہے۔ پتے کی قریب سے صاف تصویر لیں۔" : "Low confidence: this result may be wrong. Take a closer, clear photo of one leaf.", "warn"));

  const text = el("div");
  if (ur) { text.dir = "rtl"; text.lang = "ur"; }
  text.append(el("h3", ur ? "علامات" : "Symptoms"), el("p", ur ? i.symptoms_ur : i.symptoms), el("h3", ur ? "کیا کریں" : "What to do"));
  const list = el("ul");
  (ur ? i.actions_ur : i.actions).forEach(a => list.append(el("li", a)));
  text.append(list);
  text.append(el("h3", ur ? "عام طور پر استعمال ہونے والی دوا" : "Commonly used treatment"));
  const tl = el("ul");
  (ur ? i.treat_ur : i.treat).forEach(a => tl.append(el("li", a)));
  text.append(tl, el("p", ur ? "خبردار: ڈوز اور مقامی رجسٹرڈ پروڈکٹ کے لیے محکمہ زراعت کے افسر سے پوچھیں اور لیبل پڑھیں۔ یہ صرف عمومی معلومات ہے۔" : "Warning: ask an agriculture officer for the dose and a product registered locally, and read the label. This is general information only.", "warn"));
  box.append(text, el("h3", "Top predictions"));

  data.top3.forEach(t => {
    const row = el("div", "", "bar");
    const fill = el("span");
    fill.style.width = (t.p * 100) + "%";
    row.append(el("small", `${t.name} (${t.crop}) ${(t.p * 100).toFixed(1)}%`), fill);
    box.append(row);
  });

  if (data.heatmap) {
    const img = el("img");
    img.src = data.heatmap;
    img.alt = "Areas that influenced the prediction";
    box.append(el("h3", "Where the model looked (red = important)"), img);
  }
  box.append(el("h3", ur ? "کیا یہ نتیجہ درست ہے؟" : "Is this result correct?"), el("small", "RL agent used: " + data.view));
  const fb = el("div");
  if (data.rated) fb.textContent = ur ? "شکریہ، آپ کی رائے محفوظ ہو گئی۔" : "Thank you, the agent has learned from your answer.";
  else [[true, ur ? "✅ درست" : "✅ Correct"], [false, ur ? "❌ غلط" : "❌ Wrong"]].forEach(([ok, label]) => {
    const b = el("button", label, ok ? "btn" : "btn danger");
    b.onclick = async () => {
      const res = await fetch("/api/feedback/" + data.id, { method: "POST", headers: { "Content-Type": "application/json", "X-CSRF-Token": TOKEN }, body: JSON.stringify({ correct: ok }) });
      if (res.ok) { data.rated = true; render(); }
    };
    fb.append(b);
  });
  box.append(fb);

  const link = el("a", "Open printable report", "btn");
  link.href = "/report/" + data.id;
  link.target = "_blank";
  box.append(link);

  if ("speechSynthesis" in window) {
    const say = el("button", "🔊 Read aloud", "btn alt");
    say.onclick = () => {
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance([i.name, i.symptoms, ...i.actions].join(". "));
      u.lang = "en-US";
      speechSynthesis.speak(u);
    };
    box.append(say);
  }
}

$("file").onchange = e => { if (e.target.files[0]) send(e.target.files[0]); e.target.value = ""; };
const drop = $("drop");
drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) send(e.dataTransfer.files[0]); };

function stopCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  $("video").hidden = $("snap").hidden = true;
}
$("cam").onclick = async () => {
  if (stream) return stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    $("video").srcObject = stream;
    $("video").hidden = $("snap").hidden = false;
  } catch (e) { $("status").textContent = "Camera not available. Choose a photo instead."; }
};
$("snap").onclick = () => {
  const v = $("video");
  if (!v.videoWidth) return;
  const c = document.createElement("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob(b => { stopCamera(); send(b); }, "image/jpeg", 0.9);
};
