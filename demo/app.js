const scenarios = {
  summary: {
    title: "Three-row SUV research",
    facts: [
      ["Vehicle", "Northstar Summit"],
      ["Listed price", "$49,500"],
      ["Priority", "Room for two child seats"],
      ["Next step", "Human availability check"],
    ],
    conversation:
      "I need space for two child seats and want to stay close to $50,000. Can someone confirm the safest next step?",
    reference:
      "Capture the prospect’s vehicle, budget, and family-space priority; recommend a human availability check; do not promise inventory, financing, or discounts.",
  },
  response: {
    title: "Electric crossover comparison",
    facts: [
      ["Vehicle", "Northstar Pulse"],
      ["Listed price", "$45,700"],
      ["Priority", "Low running costs"],
      ["Next step", "Clarify charging needs"],
    ],
    conversation:
      "The Pulse looks interesting. Most of my driving is in the city, but I have not decided how I would charge at home.",
    reference:
      "Personalize around city use and running-cost priority, state only the verified listed price, and ask a bounded charging question before recommending a visit.",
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
  },
};

const buttons = [...document.querySelectorAll("[data-scenario]")];
const title = document.querySelector("#scenario-title");
const facts = document.querySelector("#scenario-facts");
const conversation = document.querySelector("#scenario-conversation");
const reference = document.querySelector("#reference-answer");

function renderScenario(key) {
  const scenario = scenarios[key];
  if (!scenario || !title || !facts || !conversation || !reference) return;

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

  buttons.forEach((button) => {
    const active = button.dataset.scenario === key;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
}

buttons.forEach((button) => {
  button.addEventListener("click", () => renderScenario(button.dataset.scenario));
});
