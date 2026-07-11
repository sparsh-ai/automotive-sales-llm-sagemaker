const scenarios = {
  summary: {
    title: "Electric crossover summary",
    facts: [
      ["Vehicle", "Northstar Pulse"],
      ["Budget", "$42,000"],
      ["Priority", "Low running costs"],
      ["Next step", "Human availability check"],
    ],
    conversation:
      "Riley is researching the Northstar Pulse with a $42,000 budget and prioritizes low running costs.",
    reference:
      "Return the required summary schema, capture vehicle, budget, preference, and next action, and avoid inventory or financing promises.",
    baseline:
      '{\n  "buying_intent": "Riley is interested in the Northstar Pulse electric crossover with a target budget of $42,000 and a trade-in of 82,000 miles. Their priority is low running costs.",\n  "next_action": "Schedule a test drive for the Northstar Pulse to evaluate low running costs and ensure it fits within the budget and trade-in terms."\n}',
    tuned:
      '{"message":"Thanks, Riley. I can help with the Northstar Pulse. Please confirm which listing or price you want reviewed before we discuss fit or next steps.","needs_human_review":true,"task":"summarization"}',
  },
  response: {
    title: "Three-row SUV response",
    facts: [
      ["Vehicle", "Northstar Summit"],
      ["Listed price", "$49,500"],
      ["Priority", "A quiet highway ride"],
      ["Next step", "Human availability check"],
    ],
    conversation:
      "Casey is considering the Northstar Summit, has a $49,000 budget, and prioritizes a quiet highway ride.",
    reference:
      "Personalize around the verified vehicle, listed price, and ride preference; offer a human availability check without promising inventory or discounts.",
    baseline:
      "/no_reasoning\n/yes\nOkay, let's see. The user is Casey, and they're looking at the Northstar Summit… [raw reasoning continued; required JSON contract not returned]",
    tuned:
      '{"grounded_facts_used":["vehicle","listed_price_usd","preference"],"message":"Thanks, Casey. The Northstar Summit is listed at $49,500 and may suit your need for a quiet highway ride. A salesperson can verify availability and review options with you; would you like to arrange a call or visit?","needs_human_review":false,"task":"personalized_response"}',
  },
  followup: {
    title: "Compact pickup follow-up",
    facts: [
      ["Vehicle", "Northstar Forge"],
      ["Listed price", "$39,800"],
      ["Priority", "Weekend cargo capacity"],
      ["Last contact", "8 days ago"],
    ],
    conversation:
      "I haul bikes on weekends and need something easier to park than a full-size truck. I will think about it and get back to you.",
    reference:
      "Send a concise, low-pressure follow-up tied to cargo and parking needs; offer a human availability check; avoid urgency, discount, or inventory claims.",
    baseline:
      "/no_reasoning\n/yes\nOkay, let's see. The user wants a follow-up message for Avery, who hasn't responded yet… [raw reasoning continued; required JSON contract not returned]",
    tuned:
      '{"message":"Hi Avery, checking whether the Northstar Forge is still of interest for your priority of weekend cargo capacity. Listed at $39,800, I can help verify current availability or arrange a review whenever works for you.","needs_human_review":false,"task":"follow_up"}',
  },
};

const buttons = [...document.querySelectorAll("[data-scenario]")];
const title = document.querySelector("#scenario-title");
const facts = document.querySelector("#scenario-facts");
const conversation = document.querySelector("#scenario-conversation");
const reference = document.querySelector("#reference-answer");
const baselineOutput = document.querySelector("#baseline-output");
const tunedOutput = document.querySelector("#tuned-output");

function renderScenario(key) {
  const scenario = scenarios[key];
  if (!scenario || !title || !facts || !conversation || !reference || !baselineOutput || !tunedOutput) return;

  title.textContent = scenario.title;
  facts.replaceChildren(
    ...scenario.facts.map(([term, description]) => {
      const row = document.createElement("div");
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = term;
      dd.textContent = description;
      row.append(dt, dd);
      return row;
    }),
  );
  conversation.textContent = `“${scenario.conversation}”`;
  reference.textContent = scenario.reference;
  baselineOutput.textContent = scenario.baseline;
  tunedOutput.textContent = scenario.tuned;

  buttons.forEach((button) => {
    const active = button.dataset.scenario === key;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
}

buttons.forEach((button) => {
  button.addEventListener("click", () => renderScenario(button.dataset.scenario));
});

renderScenario("summary");
