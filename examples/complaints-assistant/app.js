const orders = [
  { number: "NS-10482", product: "Northstar Echo Mini speaker", purchased_at: "12 Jul 2026", price: "€79.00", warranty_ends: "12 Jul 2028" },
  { number: "NS-09831", product: "Northstar Orbit USB-C charger", purchased_at: "03 Mar 2026", price: "€29.00", warranty_ends: "03 Mar 2028" },
  { number: "NS-09117", product: "Northstar Beam desk lamp", purchased_at: "18 Dec 2025", price: "€49.00", warranty_ends: "18 Dec 2027" }
];
const $ = (id) => document.getElementById(id);
const ordersEl = $("orders"), form = $("claimForm"), submit = $("submit"), error = $("formError"), status = $("status"), result = $("result");

// The backend's supportSystemPrompt (main.go) constrains "priority" to this
// fixed enum. Humanize it for display while data.priority (the raw value)
// stays available for the safety-state check below. Anything unrecognized
// falls back to the "needs review" label rather than showing raw text.
const PRIORITY_LABELS = {
  normal: "Normal",
  needs_human_review: "Needs human review",
  safety_review: "Safety review",
};

function renderOrders() {
  ordersEl.replaceChildren(...orders.map((order) => {
    const choice = document.createElement("label");
    choice.className = "order";
    const radio = document.createElement("input");
    radio.type = "radio"; radio.name = "order"; radio.value = order.number;
    const label = document.createElement("span");
    const name = document.createElement("b"); name.textContent = order.product;
    const meta = document.createElement("small"); meta.textContent = order.number + " · bought " + order.purchased_at;
    label.append(name, meta);
    const price = document.createElement("span"); price.className = "price"; price.textContent = order.price;
    choice.append(radio, label, price);
    return choice;
  }));
}

function showResult(data) {
  $("classification").textContent = data.classification || "Needs review";
  const priority = $("priority"); const rawPriority = data.priority || "needs_human_review";
  priority.textContent = PRIORITY_LABELS[rawPriority] || PRIORITY_LABELS.needs_human_review;
  priority.classList.toggle("safety", rawPriority === "safety_review");
  $("actions").replaceChildren(...(Array.isArray(data.recommended_actions) ? data.recommended_actions : ["Review the customer description."]).map((action) => { const item = document.createElement("li"); item.textContent = action; return item; }));
  $("reply").textContent = data.customer_reply || "A human agent needs to prepare a reply.";
  const safety = $("safety"); safety.textContent = data.safety_notice || ""; safety.hidden = !data.safety_notice;
  result.hidden = false; status.hidden = true;
  $("resultTitle").focus();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault(); error.textContent = "";
  const selected = form.querySelector('input[name="order"]:checked');
  const order = orders.find((item) => item.number === selected?.value);
  const details = $("details").value.trim();
  if (!order || !details) {
    error.textContent = !order ? "Choose an order." : "Describe the issue.";
    (order ? $("details") : ordersEl.querySelector("input")).focus();
    return;
  }
  submit.disabled = true; submit.textContent = "Preparing local draft…"; status.hidden = false; status.textContent = "Contacting the local GopherLLM server…"; result.hidden = true;
  try {
    const response = await fetch("/api/assist", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ order, issue_type: $("issueType").value, details }) });
    if (!response.ok) throw new Error((await response.text()) || "The local model did not respond.");
    showResult(await response.json());
  } catch (cause) {
    status.textContent = "No draft was generated."; error.textContent = cause.message || String(cause);
  } finally { submit.disabled = false; submit.textContent = "Ask local support assistant"; }
});
renderOrders();
