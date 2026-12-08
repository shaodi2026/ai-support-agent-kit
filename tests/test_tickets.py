import unittest

from ai_support_agent_kit.tickets import classify_ticket, extract_amount


class TestTickets(unittest.TestCase):
    def test_billing_category(self):
        ticket = classify_ticket("My invoice shows I was charged twice")
        self.assertEqual(ticket.category, "billing")

    def test_refund_category_beats_billing(self):
        ticket = classify_ticket("I want a refund for this charge on my invoice")
        self.assertEqual(ticket.category, "refund")

    def test_shipping_category(self):
        ticket = classify_ticket("Where is my package? The tracking has not updated")
        self.assertEqual(ticket.category, "shipping")

    def test_technical_category(self):
        ticket = classify_ticket("The device shows an error and is not working, is it under warranty?")
        self.assertEqual(ticket.category, "technical")

    def test_account_category(self):
        ticket = classify_ticket("I forgot my account password and cannot sign in")
        self.assertEqual(ticket.category, "account")

    def test_other_category(self):
        ticket = classify_ticket("Hello there, nice shop")
        self.assertEqual(ticket.category, "other")

    def test_urgent_priority_from_keyword(self):
        ticket = classify_ticket("Urgent: my package is lost")
        self.assertEqual(ticket.priority, "urgent")

    def test_urgent_priority_from_large_amount(self):
        ticket = classify_ticket("My order of $650 never arrived")
        self.assertEqual(ticket.priority, "urgent")

    def test_high_priority_from_refund(self):
        ticket = classify_ticket("Please process my refund")
        self.assertEqual(ticket.priority, "high")

    def test_low_priority_for_general_inquiry(self):
        ticket = classify_ticket("How do I use a coupon code? Just a question")
        self.assertEqual(ticket.priority, "low")

    def test_normal_priority_default(self):
        ticket = classify_ticket("The parcel arrived with a scratch")
        self.assertEqual(ticket.priority, "normal")

    def test_extract_amount(self):
        self.assertEqual(extract_amount("charged $1,250.50 today"), 1250.50)
        self.assertIsNone(extract_amount("order number 12345"))


if __name__ == "__main__":
    unittest.main()
