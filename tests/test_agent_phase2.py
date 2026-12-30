"""Phase 2: guided returns, confirmations, restock subscriptions, handoff tickets, customer memory,
the platform's write endpoints, and the corrective-RAG pipeline."""
import unittest

from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from agent.crag.judges import Grades, Groundedness, LexicalJudges, QueryPlan
from agent.crag.pipeline import CorrectiveRAG, build_offline_corrective_rag
from agent.crag.retrieval import BM25Index, HybridRetriever, reciprocal_rank_fusion
from agent.graph.nodes import CONFIRM_ACTIONS, interpret_confirmation
from agent.memory import customer_key, recent_issues
from api.app import create_app as create_flask_app
from api.utils import mock_store
from rag.evaluation.offline import HashingEmbedder
from rag.retrieval.vector_store import InMemoryVectorStore
from tests.agent_helpers import ALICE, BOB, CARL, ScriptedRouter, business_api, decision, make_service, turn
from tests.fakes import ScriptedChatModel

RETURN = "I want to return something"


def returns_service(**kwargs):
    table = {RETURN: decision("return_refund"),
             "return ORD-1003": decision("return_refund", order_id="ORD-1003"),
             "return ORD-1001": decision("return_refund", order_id="ORD-1001"),
             "return ORD-1004": decision("return_refund", order_id="ORD-1004"),
             "return ORD-1005": decision("return_refund", order_id="ORD-1005"),
             "ORD-1005": decision("order_status", order_id="ORD-1005"),
             "where is ORD-1001?": decision("order_status", order_id="ORD-1001"),
             "is the galaxy in stock?": decision("product_stock", product_name="galaxy"),
             "free shipping?": decision("knowledge")}
    return make_service(ScriptedRouter(table), **kwargs)


class PlatformTestCase(unittest.TestCase):
    def setUp(self):
        mock_store.reset()

    def tearDown(self):
        mock_store.reset()


class TestReturnsFlow(PlatformTestCase):
    def test_single_order_goes_straight_to_confirmation(self):
        svc = returns_service()
        out = turn(svc, "t", RETURN, CARL)
        self.assertIn("Order ORD-1003 (Noise-Cancelling Headphones)", out["reply"])
        self.assertIn("Send it back unopened by 2025-12-01", out["reply"])
        self.assertEqual(out["interrupt"]["type"], "confirm")
        self.assertEqual([o["value"] for o in out["interrupt"]["options"]], [{"approved": True}, {"approved": False}])
        self.assertEqual(mock_store.RETURNS, {})  # nothing happens before the customer confirms

    def test_confirm_creates_exactly_one_return_and_email(self):
        store = InMemoryStore()
        svc = returns_service(store=store)
        turn(svc, "t", RETURN, CARL)
        out = turn(svc, "t", "yes please", CARL)
        self.assertRegex(out["reply"], r"Return RET-\d+ is set up for order ORD-1003")
        self.assertIn("emailed the instructions to carl@example.com", out["reply"])
        self.assertIn("10 business days", out["reply"])
        self.assertEqual([r["order_id"] for r in mock_store.RETURNS.values()], ["ORD-1003"])
        self.assertEqual([e["kind"] for e in mock_store.OUTBOX], ["return_created"])
        self.assertEqual([i["kind"] for i in recent_issues(store, CARL)], ["return"])

    def test_structured_confirmation_from_a_button(self):
        svc = returns_service()
        turn(svc, "t", RETURN, CARL)
        events = list(svc.resume("t", {"approved": True, "label": "Yes, set up the return"}, CARL))
        self.assertTrue(any("is set up for order ORD-1003" in e["data"].get("content", "") for e in events))
        history = svc.get_thread("t", CARL)["messages"]
        self.assertEqual(history[-2], {"role": "user", "content": "Yes, set up the return"})

    def test_no_cancels(self):
        svc = returns_service()
        turn(svc, "t", RETURN, CARL)
        out = turn(svc, "t", "no", CARL)
        self.assertEqual(out["reply"], "OK, I haven't set up the return. Is there anything else I can help with?")
        self.assertEqual(mock_store.RETURNS, {})

    def test_anything_but_yes_is_not_consent(self):
        svc = returns_service()
        turn(svc, "t", RETURN, CARL)
        out = turn(svc, "t", "free shipping?", CARL)  # a new question instead of an answer
        self.assertTrue(out["reply"].startswith("I haven't set up the return."))
        self.assertIn("Shipping is free on orders over $50.", out["reply"])
        self.assertEqual(mock_store.RETURNS, {})

    def test_several_orders_offer_choices(self):
        svc = returns_service()
        out = turn(svc, "t", RETURN, ALICE)
        self.assertIn("Which order would you like to return?", out["reply"])
        self.assertEqual([o["value"] for o in out["interrupt"]["options"]], ["ORD-1001", "ORD-1005", "ORD-1004"])
        chosen = turn(svc, "t", "ORD-1005", ALICE)  # also what a button sends
        self.assertEqual(chosen["routes"], ["return_refund"])  # the bare ID does not trigger an order lookup too
        self.assertIn("Order ORD-1005 (Laptop Pro)", chosen["reply"])
        self.assertIn("in its sealed box", chosen["reply"])
        turn(svc, "t", "yes", ALICE)
        self.assertEqual([r["order_id"] for r in mock_store.RETURNS.values()], ["ORD-1005"])

    def test_ineligible_orders_explain_why(self):
        svc = returns_service()
        self.assertIn("hasn't been delivered yet", turn(svc, "a", "return ORD-1001", ALICE)["reply"])
        self.assertIn("closed on 2025-11-03", turn(svc, "b", "return ORD-1004", ALICE)["reply"])
        self.assertEqual(mock_store.RETURNS, {})

    def test_someone_elses_order_cannot_be_returned(self):
        svc = returns_service()
        out = turn(svc, "t", "return ORD-1003", BOB)
        self.assertIn("couldn't find an order with the number ORD-1003", out["reply"])
        self.assertEqual(mock_store.RETURNS, {})

    def test_second_return_for_the_same_order_is_refused(self):
        svc = returns_service()
        turn(svc, "a", RETURN, CARL)
        turn(svc, "a", "yes", CARL)
        out = turn(svc, "b", RETURN, CARL)
        self.assertRegex(out["reply"], r"There's already a return \(RET-\d+\) for order ORD-1003")
        self.assertEqual(len(mock_store.RETURNS), 1)

    def test_anonymous_must_sign_in(self):
        svc = returns_service()
        self.assertIn("Please sign in", turn(svc, "t", RETURN, None)["reply"])

    def test_create_is_idempotent_per_thread(self):
        api = business_api()
        first = api.create_return("ORD-1003", CARL, "t:return:ORD-1003")
        again = api.create_return("ORD-1003", CARL, "t:return:ORD-1003")
        self.assertEqual((first.status, again.status), ("created", "replayed"))
        self.assertEqual(first.data["return_id"], again.data["return_id"])
        self.assertEqual(len(mock_store.OUTBOX), 1)


class TestConfirmationInterpretation(unittest.TestCase):
    def test_rules(self):
        spec = CONFIRM_ACTIONS["create_return"]
        for text in ("yes", "Yes please", "ok", "go ahead", "Sure, do it"):
            self.assertEqual(interpret_confirmation(text, spec)[0], "yes", text)
        for text in ("no", "No thanks", "cancel", "don't", "never mind"):
            self.assertEqual(interpret_confirmation(text, spec)[0], "no", text)
        for text in ("maybe", "what's the weather", "is it free?", "yesterday I ordered"):
            self.assertEqual(interpret_confirmation(text, spec)[0], "other", text)
        self.assertEqual(interpret_confirmation({"approved": False}, spec), ("no", "No, cancel"))

    def test_a_yes_that_is_taken_back_or_qualified_is_not_consent(self):
        spec = CONFIRM_ACTIONS["create_return"]
        for text in ("ok actually don't go ahead", "Yes... no wait, cancel that", "sure, but not now",
                     "yes, but what if it's opened?", "ok what does sealed mean?", "ok let me think about it",
                     "Yes, return ORD-1004 instead", "okay, tomorrow maybe"):
            self.assertNotEqual(interpret_confirmation(text, spec)[0], "yes", text)

    def test_natural_yes(self):
        spec = CONFIRM_ACTIONS["create_return"]
        for text in ("Yes, please go ahead.", "Yes, that's right, thank you!", "ok thanks", "Yes, set up the return",
                     "Sure, please go ahead with the return", "Yes, please email me the instructions", "Y"):
            self.assertEqual(interpret_confirmation(text, spec)[0], "yes", text)

    def test_natural_no(self):
        spec = CONFIRM_ACTIONS["create_return"]
        for text in ("Actually, never mind\u2014please don\u2019t go ahead with the return.", "I changed my mind",
                     "please don\u2019t", "Actually no", "please cancel", "ok actually don't go ahead",
                     "Yes... no wait, cancel that", "sure, but not now", "I'd rather not"):
            self.assertEqual(interpret_confirmation(text, spec)[0], "no", text)
        for text in ("what if I don't open it?", "I don't understand", "I want to cancel my order ORD-1002"):
            self.assertEqual(interpret_confirmation(text, spec)[0], "other", text)


class TestRestockOffer(PlatformTestCase):
    def test_subscribe_after_out_of_stock(self):
        store = InMemoryStore()
        svc = returns_service(store=store)
        out = turn(svc, "t", "is the galaxy in stock?", ALICE)
        self.assertTrue(out["reply"].endswith("Would you like me to email you when it's back in stock?"))
        done = turn(svc, "t", "yes", ALICE)
        self.assertEqual(done["reply"], "Done! We'll email you at alice@example.com when the Galaxy S21 is back in stock.")
        self.assertEqual([s["product_name"] for s in mock_store.SUBSCRIPTIONS.values()], ["Galaxy S21"])
        self.assertEqual(recent_issues(store, ALICE)[0]["kind"], "restock_subscription")

    def test_moving_on_declines_silently(self):
        svc = returns_service()
        turn(svc, "t", "is the galaxy in stock?", ALICE)
        out = turn(svc, "t", "where is ORD-1001?", ALICE)
        self.assertEqual(out["reply"], "Order ORD-1001 has shipped and should arrive by 2025-11-08.")
        self.assertEqual(mock_store.SUBSCRIPTIONS, {})


class TestHandoff(PlatformTestCase):
    def test_ticket_carries_summary_and_transcript(self):
        store = InMemoryStore()
        svc = make_service(ScriptedRouter({"where is ORD-1001?": decision("order_status", order_id="ORD-1001"),
                                           "get me a human": decision("handoff")}), store=store)
        turn(svc, "t", "where is ORD-1001?", ALICE)
        out = turn(svc, "t", "get me a human", ALICE)
        (ticket,) = mock_store.TICKETS.values()
        self.assertIn(ticket["ticket_id"], out["reply"])
        self.assertIn("order_id=ORD-1001", ticket["summary"])
        self.assertEqual(ticket["transcript"][0], {"role": "customer", "content": "where is ORD-1001?"})
        self.assertEqual(recent_issues(store, ALICE)[0]["kind"], "handoff")
        again = turn(svc, "t", "get me a human", ALICE)  # one ticket per conversation
        self.assertIn(ticket["ticket_id"], again["reply"])
        self.assertEqual(len(mock_store.TICKETS), 1)

    def test_anonymous_handoff_works(self):
        svc = make_service(ScriptedRouter({"human please": decision("handoff")}))
        self.assertIn("ticket TCK-", turn(svc, "t", "human please", None)["reply"])

    def test_knowledge_gap_offers_a_person(self):
        class Abstains:
            def answer(self, question, history=None):
                return {"answer": "", "sources": [], "abstained": True, "kb_gap": True}

        store = InMemoryStore()
        svc = make_service(ScriptedRouter({"gift wrap?": decision("knowledge")}), knowledge=Abstains(), store=store)
        out = turn(svc, "t", "gift wrap?", ALICE)
        self.assertEqual(out["reply"], "I don't have that information. Would you like me to connect you with our "
                                       "support team?")
        self.assertEqual(out["interrupt"]["action"], "handoff")
        self.assertEqual([i.value["question"] for i in store.search(("analytics", "kb_gaps"))], ["gift wrap?"])
        self.assertIn("ticket TCK-", turn(svc, "t", "yes", ALICE)["reply"])
        self.assertEqual(next(iter(mock_store.TICKETS.values()))["reason"], "kb_gap")


class TestCustomerMemory(unittest.TestCase):
    def test_key_hides_and_normalises_the_email(self):
        self.assertEqual(customer_key("Alice@Example.com "), customer_key("alice@example.com"))
        self.assertNotIn(".", customer_key(ALICE))
        self.assertNotIn("alice", customer_key(ALICE))


class TestPlatformEndpoints(PlatformTestCase):
    def setUp(self):
        super().setUp()
        self.client = create_flask_app().test_client()

    def test_identity_required(self):
        self.assertEqual(self.client.get("/api/customers/me/orders").status_code, 401)
        self.assertEqual(self.client.post("/api/returns", json={"order_id": "ORD-1003", "idempotency_key": "k"}).status_code, 401)

    def test_validation(self):
        resp = self.client.post("/api/returns", json={"order_id": "ORD-1003"}, headers={"X-Customer-Email": CARL})
        self.assertEqual(resp.status_code, 400)

    def test_restock_subscription_is_one_per_product(self):
        h = {"X-Customer-Email": ALICE}
        first = self.client.post("/api/restock-subscriptions", json={"product_name": "galaxy", "idempotency_key": "a"}, headers=h)
        second = self.client.post("/api/restock-subscriptions", json={"product_name": "Galaxy S21", "idempotency_key": "b"}, headers=h)
        self.assertEqual((first.status_code, second.status_code), (201, 200))
        self.assertEqual(len(mock_store.SUBSCRIPTIONS), 1)


class TestHybridRetrieval(unittest.TestCase):
    def test_bm25_ranks_exact_terms(self):
        docs = [{"id": "a", "text": "Payments are PCI-DSS Level 1 compliant."},
                {"id": "b", "text": "We ship to 50 countries."}]
        self.assertEqual(BM25Index(docs).search("PCI-DSS compliance?")[0][0]["id"], "a")
        self.assertEqual(BM25Index(docs).search("unrelated words"), [])

    def test_rrf(self):
        fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
        self.assertEqual(fused[0][0], "b")

    def test_hybrid_finds_keyword_only_matches(self):
        chunks = [{"id": "x", "text": "Domestic shipping costs $5.99.", "metadata": {"source": "ship.md"}},
                  {"id": "y", "text": "Returns are accepted within 30 days.", "metadata": {"source": "ret.md"}}]

        class Blind:  # a dense side that knows nothing: BM25 must carry the query
            def embed_query(self, text):
                return [1.0, 0.0]

            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]

        store = InMemoryVectorStore()
        store.add_documents([{**c, "embedding": [0.0, 1.0]} for c in chunks])
        results = HybridRetriever(store, Blind(), chunks).retrieve("domestic shipping cost", top_k=1)
        self.assertEqual(results[0]["id"], "x")
        self.assertNotIn("embedding", results[0])
        self.assertIsNotNone(results[0]["bm25_score"])

    def test_hyde_only_feeds_the_dense_side(self):
        seen = []
        embedder = HashingEmbedder()
        chunks = [{"id": "x", "text": "Domestic shipping costs $5.99.", "metadata": {}}]
        store = InMemoryVectorStore(embedder=embedder)
        store.add_documents([dict(c) for c in chunks])
        HybridRetriever(store, embedder, chunks, hyde_fn=lambda q: seen.append(q) or "hypothetical").retrieve(
            "cost?", use_hyde=True)
        self.assertEqual(seen, ["cost?"])


class TestCorrectiveRAG(unittest.TestCase):
    def test_offline_answers_with_sources(self):
        result = build_offline_corrective_rag(business_api()).answer("How much does international shipping cost?")
        self.assertFalse(result["abstained"])
        self.assertIn("$19.99", result["answer"])
        self.assertEqual(result["sources"][0]["source"], "payment_and_shipping_options.md")
        self.assertEqual(result["attempts"], 1)

    def test_offline_abstains_on_a_gap(self):
        result = build_offline_corrective_rag(business_api()).answer("Do you offer gift wrapping?")
        self.assertTrue(result["abstained"])
        self.assertTrue(result["kb_gap"])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual((result["answer"], result["sources"]), ("", []))

    def test_retry_uses_grader_feedback_then_succeeds(self):
        class Judges(LexicalJudges):
            def __init__(self):
                super().__init__()
                self.plans, self.grades = [], 0

            def plan(self, question, history, feedback=None):
                self.plans.append(feedback)
                return QueryPlan(search_query=question, use_hyde=False)

            def grade(self, question, docs):
                self.grades += 1
                return Grades(relevant=[] if self.grades == 1 else [1], reason="off topic")

        judges = Judges()
        crag = build_offline_corrective_rag(business_api())
        crag = CorrectiveRAG(crag.retriever, judges, ScriptedChatModel(responses=[AIMessage("Shipping costs $5.99.")]))
        result = crag.answer("domestic shipping cost?")
        self.assertEqual(result["attempts"], 2)
        self.assertIsNone(judges.plans[0])
        self.assertIn("off topic", judges.plans[1])
        self.assertFalse(result["abstained"])

    def test_ungrounded_answer_is_not_returned(self):
        class Strict(LexicalJudges):
            def check(self, answer, docs):
                return Groundedness(grounded=False, unsupported=["made-up fact"])

        base = build_offline_corrective_rag(business_api())
        crag = CorrectiveRAG(base.retriever, Strict(),
                             ScriptedChatModel(responses=[AIMessage("Shipping is free forever.")] * 3))
        result = crag.answer("domestic shipping cost?")
        self.assertTrue(result["abstained"])
        self.assertFalse(result["kb_gap"])  # the knowledge was there; the answer wasn't supported
        self.assertEqual(result["answer"], "")


if __name__ == "__main__":
    unittest.main()
