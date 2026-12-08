import unittest

from scripts import eval_toolcall
from trainer import train_agent


class ToolUnitConversionTests(unittest.TestCase):
    def check_conversion(self, value, source, target, expected):
        arguments = {"value": value, "from_unit": source, "to_unit": target}
        training = train_agent.execute_tool("unit_converter", arguments)
        evaluation = eval_toolcall.execute_tool("unit_converter", arguments)
        self.assertAlmostEqual(training["result"], expected, places=4)
        self.assertAlmostEqual(evaluation["result"], expected, places=2)

    def test_bundled_temperature_evaluation_case(self):
        self.check_conversion(30, "celsius", "fahrenheit", 86)

    def test_temperature_offsets_and_inverse(self):
        for value, source, target, expected in [
            (0, "celsius", "fahrenheit", 32),
            (32, "fahrenheit", "celsius", 0),
            (212, "fahrenheit", "celsius", 100),
            (-40, "celsius", "fahrenheit", -40),
            (-40, "fahrenheit", "celsius", -40),
        ]:
            with self.subTest(value=value, source=source, target=target):
                self.check_conversion(value, source, target, expected)

    def test_weight_and_inverse_length_do_not_use_km_to_miles(self):
        self.check_conversion(10, "kg", "pounds", 22.0462)
        self.check_conversion(10, "miles", "km", 16.0934)
        self.check_conversion(10, "feet", "meters", 3.048)

    def test_existing_km_to_miles_case(self):
        self.check_conversion(100, "km", "miles", 62.1371)

    def test_unit_case_is_preserved(self):
        self.check_conversion(30, "Celsius", "Fahrenheit", 86)

    def test_unsupported_conversion_does_not_fabricate_a_result(self):
        arguments = {"value": 10, "from_unit": "kg", "to_unit": "km"}
        self.assertIn("error", train_agent.execute_tool("unit_converter", arguments))
        self.assertIn("error", eval_toolcall.execute_tool("unit_converter", arguments))


if __name__ == "__main__":
    unittest.main()
