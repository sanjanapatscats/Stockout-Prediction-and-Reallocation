"""Entry point.

Real run:   python runPipeline.py --input data/ --outDir outputs            (needs OPENAI_API_KEY)
Download:   python runPipeline.py --download data/ --outDir outputs
Offline test: python runPipeline.py --input testData/ --outDir testOutputs --mock
"""
import argparse
import json
from pathlib import Path

from assignPrices import applyPricesToData, assignSkuPrices
from buildSkuFeatures import buildSkuFeatures
from config import openAiModel, outputDirDefault
from labelCategories import labelAllCategories
from llmClients import getLlmClient
from loadData import downloadDataset, findParquetFiles
from validatePrices import runAllChecks


def parseArgs():
    parser = argparse.ArgumentParser(description="Generate SKU prices for FreshRetailNet-50K")
    parser.add_argument("--input", help="parquet file or folder")
    parser.add_argument("--download", help="folder to download the dataset into first")
    parser.add_argument("--outDir", default=outputDirDefault)
    parser.add_argument("--model", default=openAiModel)
    parser.add_argument("--mock", action="store_true", help="use the offline mock instead of OpenAI (testing only)")
    parser.add_argument("--skipWrite", action="store_true", help="skip writing the full priced parquet")
    return parser.parse_args()


def countDiscountIssues(parquetPaths):
    """Count rows with discount above 1 (we cap them at 1 when computing price)."""
    from loadData import iterBatches
    nAbove, nRows = 0, 0
    for batch in iterBatches(parquetPaths, ["discount"]):
        nAbove += int((batch["discount"] > 1).sum())
        nRows += len(batch)
    return {"rowsWithDiscountAboveOne": nAbove, "totalRows": nRows}


def main():
    args = parseArgs()
    outDir = Path(args.outDir)
    outDir.mkdir(parents=True, exist_ok=True)

    if args.download:
        parquetPaths = downloadDataset(args.download)
    else:
        parquetPaths = findParquetFiles(args.input)

    print("1/5 building SKU features ...")
    features = buildSkuFeatures(parquetPaths)
    features.to_csv(outDir / "skuFeatures.csv", index=False)

    print("2/5 labeling categories with the LLM (cached) ...")
    llmClient = getLlmClient(args.mock, args.model)
    firstLabels, secondLabels = labelAllCategories(features, llmClient, outDir / "categoryLabels.json")

    print("3/5 assigning SKU prices ...")
    skuPrices = assignSkuPrices(features, secondLabels)
    skuPrices.to_csv(outDir / "skuPrices.csv", index=False)

    print("4/5 validating ...")
    validation = runAllChecks(skuPrices)
    (outDir / "validation.json").write_text(json.dumps(validation, indent=2))
    for check in validation["checks"]:
        print(f"   {'PASS' if check['passed'] else 'FAIL'}  {check['name']}: {check['value']} (rule {check['rule']})")

    if not args.skipWrite:
        print("5/5 writing priced dataset ...")
        applyPricesToData(parquetPaths, skuPrices, outDir / "pricedData.parquet")

    metrics = {
        "nSkus": int(len(skuPrices)),
        "nFirstCategories": len(firstLabels),
        "nSecondCategories": len(secondLabels),
        "firstLevelFallbacks": sum(v["usedFallback"] for v in firstLabels.values()),
        "secondLevelFallbacks": sum(v["usedFallback"] for v in secondLabels.values()),
        "llm": llmClient.usageSummary(),
        "discount": countDiscountIssues(parquetPaths),
    }
    (outDir / "runMetrics.json").write_text(json.dumps(metrics, indent=2))
    print("done.", "all checks passed" if validation["allPassed"] else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
