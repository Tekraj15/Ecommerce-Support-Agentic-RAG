"""Conversation-graph behaviour: flows, slot filling, multi-intent, identity, failures, persistence,
and parity with the Rasa stories and rules this agent replaces."""
import unittest

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from tests.agent_helpers import (ALICE, BOB, CARL, FakeKnowledge, ScriptedRouter, business_api, decision,
                                 make_service, turn)


class TestOrderStatus(unittest.TestCase):
    def test_order_with_id(self):
        svc = make_service(ScriptedRouter({"where is ORD-1001?": decision("order_status", order_id="ORD-1001")}))
        out = turn(svc, "t", "where is ORD-1001?")
        self.assertEqual(out["reply"], "Order ORD-1001 has shipped and should arrive by 2025-11-08.")
        self.assertEqual(out["routes"], ["order_status"])
        self.assertIsNone(out["interrupt"])

    def test_ids_are_normalised(self):
        svc = make_service(ScriptedRouter({"status of ord1002": decision("order_status", order_id="ord1002")}))
        self.assertIn("ORD-1002 is still being processed", turn(svc, "t", "status of ord1002", BOB)["reply"])

    def test_bare_number_means_ord_prefix(self):
        svc = make_service(ScriptedRouter({"order 1003?": decision("order_status", order_id="1003")}))
        self.assertEqual(turn(svc, "t", "order 1003?", CARL)["reply"], "Order ORD-1003 was delivered on 2025-11-01.")

    def test_missing_id_is_asked_for_and_resumed(self):
        router = ScriptedRouter({"where is my order?": decision("order_status"),
                                 "it's ORD-1001": decision("order_status", order_id="ORD-1001")})
        svc = make_service(router)
        first = turn(svc, "t", "where is my order?")
        self.assertEqual(first["reply"], "Could you share your order number? It looks like ORD-1001.")
        self.assertEqual(first["interrupt"], {"type": "input", "slot": "order_id",
                                              "prompt": "Could you share your order number? It looks like ORD-1001."})
        self.assertTrue(first["done"]["awaiting_input"])

        second = turn(svc, "t", "it's ORD-1001")
        self.assertEqual(second["reply"], "Order ORD-1001 has shipped and should arrive by 2025-11-08.")
        self.assertIsNone(second["interrupt"])
        self.assertEqual(router.calls[-1], ("it's ORD-1001", "order_id"))  # the router knew what was asked

        history = svc.get_thread("t", ALICE)["messages"]
        self.assertEqual([m["role"] for m in history], ["user", "assistant", "user", "assistant"])

    def test_id_found_in_reply_without_router_extraction(self):
        router = ScriptedRouter({"track my order": decision("order_status")})  # the reply itself is unscripted
        svc = make_service(router)
        turn(svc, "t", "track my order")
        self.assertIn("ORD-1001 has shipped", turn(svc, "t", "sure: ORD-1001")["reply"])

    def test_gives_up_after_two_unanswered_questions(self):
        svc = make_service(ScriptedRouter({"track my order": decision("order_status")}))
        turn(svc, "t", "track my order")
        again = turn(svc, "t", "hmm")
        self.assertEqual(again["reply"], "I couldn't find an order number in that. Could you send it again? "
                                         "It looks like ORD-1001.")
        final = turn(svc, "t", "dunno")
        self.assertIn("I still don't have an order number", final["reply"])
        self.assertIsNone(final["interrupt"])

    def test_change_of_subject_while_asked_for_an_id(self):
        router = ScriptedRouter({"track my order": decision("order_status"),
                                 "actually, is the galaxy in stock?": decision("product_stock", product_name="galaxy")})
        svc = make_service(router)
        turn(svc, "t", "track my order")
        out = turn(svc, "t", "actually, is the galaxy in stock?")
        self.assertEqual(out["routes"], ["product_stock"])
        self.assertIn("Galaxy S21", out["reply"])
        self.assertIsNone(out["interrupt"])

    def test_other_customers_order_looks_missing(self):
        svc = make_service(ScriptedRouter({"where is ORD-1002?": decision("order_status", order_id="ORD-1002")}))
        out = turn(svc, "t", "where is ORD-1002?", ALICE)
        self.assertEqual(out["reply"], "I couldn't find an order with the number ORD-1002 on your account. "
                                       "Could you check it?")
        self.assertNotIn("Processing", out["reply"])

    def test_anonymous_customer_must_sign_in(self):
        svc = make_service(ScriptedRouter({"where is ORD-1001?": decision("order_status", order_id="ORD-1001")}))
        self.assertEqual(turn(svc, "t", "where is ORD-1001?", None)["reply"],
                         "Please sign in so I can look up your orders.")

    def test_order_id_is_remembered_for_follow_ups(self):
        router = ScriptedRouter({"where is ORD-1001?": decision("order_status", order_id="ORD-1001"),
                                 "and now?": decision("order_status")})
        svc = make_service(router)
        turn(svc, "t", "where is ORD-1001?")
        self.assertIn("ORD-1001", turn(svc, "t", "and now?")["reply"])


class TestProductStock(unittest.TestCase):
    def svc(self, table):
        return make_service(ScriptedRouter(table))

    def test_in_stock(self):
        svc = self.svc({"laptop pro stock?": decision("product_stock", product_name="laptop pro")})
        self.assertEqual(turn(svc, "t", "laptop pro stock?")["reply"], "Yes, we have 8 units of the Laptop Pro in stock.")

    def test_out_of_stock_with_restock_date(self):
        svc = self.svc({"galaxy s21?": decision("product_stock", product_name="Galaxy S21")})
        self.assertEqual(turn(svc, "t", "galaxy s21?")["reply"],
                         "We're out of stock on the Galaxy S21 right now. We expect more on 2025-11-20.")

    def test_misspelled_partial_name(self):
        svc = self.svc({"noise canceling ones?": decision("product_stock", product_name="noise canceling")})
        self.assertIn("45 units of the Noise-Cancelling Headphones", turn(svc, "t", "noise canceling ones?")["reply"])

    def test_unknown_product(self):
        svc = self.svc({"any airpods?": decision("product_stock", product_name="airpods")})
        self.assertEqual(turn(svc, "t", "any airpods?")["reply"],
                         "I couldn't find \"airpods\" in our catalogue. Could you check the product name?")

    def test_product_named_in_message_without_extraction(self):
        svc = self.svc({"is the Laptop Pro available": decision("product_stock")})
        self.assertIn("Laptop Pro", turn(svc, "t", "is the Laptop Pro available")["reply"])

    def test_asks_for_the_product_and_accepts_a_bare_answer(self):
        svc = self.svc({"is it in stock?": decision("product_stock")})
        first = turn(svc, "t", "is it in stock?")
        self.assertEqual(first["interrupt"]["slot"], "product_name")
        self.assertIn("Galaxy S21", turn(svc, "t", "the galaxy one")["reply"])


class TestMultiIntent(unittest.TestCase):
    def test_two_routes_one_message(self):
        text = "where is ORD-1001 and is the galaxy in stock?"
        svc = make_service(ScriptedRouter({text: decision("order_status", "product_stock", order_id="ORD-1001",
                                                          product_name="galaxy")}))
        out = turn(svc, "t", text)
        self.assertEqual(out["routes"], ["order_status", "product_stock"])
        self.assertEqual(out["reply"], "Order ORD-1001 has shipped and should arrive by 2025-11-08.\n\n"
                                       "We're out of stock on the Galaxy S21 right now. We expect more on 2025-11-20.")
        self.assertEqual(sum(e["event"] == "message" for e in out["events"]), 1)

    def test_second_route_needs_a_slot(self):
        text = "is the laptop pro in stock and where's my order?"
        router = ScriptedRouter({text: decision("product_stock", "order_status", product_name="laptop pro"),
                                 "ORD-1001": decision("order_status", order_id="ORD-1001")})
        svc = make_service(router)
        first = turn(svc, "t", text)
        self.assertEqual(first["reply"], "Yes, we have 8 units of the Laptop Pro in stock.\n\n"
                                         "Could you share your order number? It looks like ORD-1001.")
        self.assertEqual(first["interrupt"]["slot"], "order_id")
        self.assertIn("ORD-1001 has shipped", turn(svc, "t", "ORD-1001")["reply"])


class TestConversationRoutes(unittest.TestCase):
    def test_smalltalk_variants(self):
        svc = make_service(ScriptedRouter({t: decision("smalltalk") for t in ("hi there", "thanks!", "bye", "lol")}))
        self.assertTrue(turn(svc, "a", "hi there")["reply"].startswith("Hello! I can track orders"))
        self.assertTrue(turn(svc, "b", "thanks!")["reply"].startswith("You're welcome"))
        self.assertTrue(turn(svc, "c", "bye")["reply"].startswith("Thanks for chatting"))
        self.assertTrue(turn(svc, "d", "lol")["reply"].startswith("Happy to chat"))

    def test_out_of_scope_and_handoff(self):
        svc = make_service(ScriptedRouter({"write a poem": decision("out_of_scope"),
                                           "get me a human": decision("handoff")}))
        self.assertIn("I can only help with shopping", turn(svc, "a", "write a poem")["reply"])
        out = turn(svc, "b", "get me a human")
        self.assertIn("connect you with a member of our support team", out["reply"])
        self.assertTrue(out["done"]["handoff"])

    def test_two_unclear_turns_hand_off(self):
        svc = make_service(ScriptedRouter())  # everything is unclear
        first = turn(svc, "t", "asdf")
        self.assertEqual(first["routes"], ["clarify"])
        second = turn(svc, "t", "qwer")
        self.assertEqual(second["routes"], ["handoff"])
        self.assertIn("I'm having trouble understanding", second["reply"])
        self.assertTrue(second["done"]["handoff"])

    def test_clear_turn_resets_the_failure_count(self):
        svc = make_service(ScriptedRouter({"hello": decision("smalltalk")}))
        turn(svc, "t", "asdf")
        turn(svc, "t", "hello")
        self.assertEqual(turn(svc, "t", "qwer")["routes"], ["clarify"])

    def test_low_confidence_becomes_clarify(self):
        svc = make_service(ScriptedRouter({"maybe orders?": decision("order_status", confidence=0.3)}))
        self.assertEqual(turn(svc, "t", "maybe orders?")["routes"], ["clarify"])

    def test_router_failure_becomes_clarify(self):
        svc = make_service(ScriptedRouter({"boom": TimeoutError("provider timeout")}))
        with self.assertLogs("agent.graph.nodes", level="ERROR"):
            out = turn(svc, "t", "boom")
        self.assertEqual(out["routes"], ["clarify"])

    def test_return_instructions_come_from_the_policy_api(self):
        svc = make_service(ScriptedRouter({"I want to return my laptop": decision("return_refund")}))
        self.assertEqual(turn(svc, "t", "I want to return my laptop")["reply"],
                         "To start a return, fill in the return form at https://forms.gle/return-form-dummy-link "
                         "with your order number. Most items can be returned within 30 days, unopened.")


class TestKnowledge(unittest.TestCase):
    def test_answer_with_citations(self):
        knowledge = FakeKnowledge()
        svc = make_service(ScriptedRouter({"free shipping?": decision("knowledge")}), knowledge=knowledge)
        out = turn(svc, "t", "free shipping?")
        self.assertEqual(out["reply"], "Shipping is free on orders over $50.")
        self.assertEqual(out["done"]["citations"], [{"source": "payment_and_shipping_options.md", "score": 0.71}])
        self.assertEqual(knowledge.questions, ["free shipping?"])

    def test_unavailable_knowledge(self):
        svc = make_service(ScriptedRouter({"free shipping?": decision("knowledge")}),
                           knowledge=FakeKnowledge(unavailable=True))
        with self.assertLogs("agent.graph.nodes", level="WARNING"):
            out = turn(svc, "t", "free shipping?")
        self.assertIn("I can't look up store policies right now", out["reply"])

    def test_citations_reset_each_turn(self):
        svc = make_service(ScriptedRouter({"free shipping?": decision("knowledge"), "hi": decision("smalltalk")}))
        turn(svc, "t", "free shipping?")
        self.assertEqual(turn(svc, "t", "hi")["done"]["citations"], [])


class TestBusinessAPIDown(unittest.TestCase):
    def test_service_unavailable_reply(self):
        def refuse(request):
            raise httpx.ConnectError("connection refused")

        svc = make_service(ScriptedRouter({"where is ORD-1001?": decision("order_status", order_id="ORD-1001")}),
                           business=business_api(httpx.MockTransport(refuse)))
        with self.assertLogs("agent.graph.nodes", level="ERROR"):
            out = turn(svc, "t", "where is ORD-1001?")
        self.assertEqual(out["reply"], "I can't reach our order system right now. Please try again in a few minutes.")


class TestPersistence(unittest.TestCase):
    def test_pending_question_survives_a_new_graph_instance(self):
        # The same saver with a freshly built graph and service mimics a process restart.
        # A real Postgres restart is exercised in the Phase 1 smoke test.
        saver = InMemorySaver()
        table = {"where is my order?": decision("order_status"), "ORD-1001": decision("order_status", order_id="ORD-1001")}
        turn(make_service(ScriptedRouter(table), saver=saver), "t", "where is my order?")
        restarted = make_service(ScriptedRouter(table), saver=saver)
        self.assertIsNotNone(restarted.get_thread("t", ALICE)["interrupt"])
        self.assertIn("ORD-1001 has shipped", turn(restarted, "t", "ORD-1001")["reply"])


class TestRasaParity(unittest.TestCase):
    """Each story and rule in rasa/data/{stories,rules}.yml, run through the new graph."""

    def test_story_check_order_status(self):
        # story: check_order_status{order_id: ORD6573} -> action_get_order_status (not in the mock data)
        svc = make_service(ScriptedRouter({"Where is my order ORD6573?": decision("order_status", order_id="ORD6573")}))
        self.assertIn("couldn't find an order with the number ORD-6573", turn(svc, "t", "Where is my order ORD6573?")["reply"])

    def test_story_product_stock_inquiry(self):
        # story: inquire_product_stock{product_name: Men's cotton jacket} -> action_get_product_stock
        text = "Is the Men's cotton jacket in stock?"
        svc = make_service(ScriptedRouter({text: decision("product_stock", product_name="Men's cotton jacket")}))
        self.assertIn("couldn't find \"Men's cotton jacket\" in our catalogue", turn(svc, "t", text)["reply"])

    def test_story_and_rule_return_request(self):
        # story + rule: request_return -> utter_return_instructions
        svc = make_service(ScriptedRouter({"I want to return my order": decision("return_refund")}))
        self.assertIn("return form", turn(svc, "t", "I want to return my order")["reply"])

    def test_rule_greet(self):
        # rule: greet -> utter_greet
        svc = make_service(ScriptedRouter({"hello": decision("smalltalk")}))
        self.assertTrue(turn(svc, "t", "hello")["reply"].startswith("Hello!"))

    def test_rule_ask_for_order_id(self):
        # rule: check_order_status (no id) -> utter_ask_order_id
        svc = make_service(ScriptedRouter({"check my order status": decision("order_status")}))
        self.assertEqual(turn(svc, "t", "check my order status")["interrupt"]["slot"], "order_id")


class TestMessageHistory(unittest.TestCase):
    def test_one_assistant_message_per_turn(self):
        svc = make_service(ScriptedRouter({"hi": decision("smalltalk")}))
        turn(svc, "t", "hi")
        values = svc.graph.get_state({"configurable": {"thread_id": "t"}}).values
        self.assertEqual([type(m) for m in values["messages"]], [HumanMessage, AIMessage])
        self.assertEqual(values["owner"], ALICE)
        self.assertEqual(values.get("replies"), [])


if __name__ == "__main__":
    unittest.main()
