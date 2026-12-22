"""Unit tests for the key project functions (run from repository root)."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def load_module(name, file):
    spec=importlib.util.spec_from_file_location(name,ROOT/file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

churn=load_module("churn","customer-churn-prediction/train.py")
basket=load_module("basket","market-basket-analysis/analyze.py")
churn_gen=load_module("churn_gen","customer-churn-prediction/generate_data.py")
basket_gen=load_module("basket_gen","market-basket-analysis/generate_data.py")

class ChurnTests(unittest.TestCase):
    def test_data_is_deterministic(self):
        pd.testing.assert_frame_equal(churn_gen.generate(50),churn_gen.generate(50))
    def test_preprocessing_unseen_categories_and_missing_value(self):
        df=churn_gen.generate(60)
        X=df[churn.FEATURES]
        transformer=churn.preprocessing().fit(X)
        query=X.iloc[:1].copy()
        query["Contract"]="Other"
        query["MonthlyCharges"]=float("nan")
        self.assertEqual(transformer.transform(query).shape[0],1)
    def test_load_rejects_duplicate_id(self):
        df=churn_gen.generate(50)
        df.loc[1,"customerID"]=df.loc[0,"customerID"]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"bad.csv"
            df.to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,"Duplicate customer"):
                churn.load_data(path)

class BasketTests(unittest.TestCase):
    def test_known_support_confidence_lift(self):
        baskets=[frozenset(["A","B"]),frozenset(["A","B"]),frozenset(["A"]),frozenset(["C"])]
        frequent=basket.apriori(baskets,.5,3)
        self.assertAlmostEqual(frequent[frozenset(["A","B"])],.5)
        result=basket.rules(frequent,0,0,4)
        rule=result[(result.antecedent=="A")&(result.consequent=="B")].iloc[0]
        self.assertAlmostEqual(rule.confidence,2/3)
        self.assertAlmostEqual(rule.lift,4/3)
        self.assertEqual(rule.basket_count,2)
    def test_frequent_triple(self):
        data=[frozenset("ABC"),frozenset("ABC"),frozenset("AB"),frozenset("D")]
        self.assertAlmostEqual(basket.apriori(data,.5,3)[frozenset("ABC")],.5)
        self.assertNotIn(frozenset("ABC"),basket.apriori(data,.5,2))
    def test_generator_is_deterministic(self):
        pd.testing.assert_frame_equal(basket_gen.generate(40),basket_gen.generate(40))
    def test_duplicate_items_are_removed(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"basket.csv"
            path.write_text("transaction_id,item\n01,A\n01,A\n01,B\n02,B\n")
            self.assertEqual(basket.load_baskets(path),[frozenset("AB"),frozenset("B")])

if __name__=="__main__":
    unittest.main()
