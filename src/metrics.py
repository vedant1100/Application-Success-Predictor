from sklearn.metrics import classification_report


def display(y_test, best_pred, out):
    report = classification_report(y_test, best_pred, zero_division=0)
    print("\nFinal classification report:\n", report)

    while True:
        answer = input("Save this classification report to a file? (yes/no): ").strip().lower()
        if answer in {"yes", "y"}:
            report_path = out / "baseline_results.txt"
            report_path.write_text(
                f"Final classification report:\n{report}\n",
                encoding="utf-8"
            )
            print(f"Report saved to {report_path.resolve()} (existing contents overwritten).")
            break
        if answer in {"no", "n"}:
            print("Report not saved.")
            break
        print("Please answer yes or no.")
