.PHONY: test demo bench fault-replay serve

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src python3 -m freshline_backhaul_sort.cli demo

bench:
	PYTHONPATH=src python3 -m freshline_backhaul_sort.cli bench --items 400

fault-replay:
	PYTHONPATH=src python3 -m freshline_backhaul_sort.cli fault-replay

serve:
	PYTHONPATH=src python3 -m freshline_backhaul_sort.cli serve --host 0.0.0.0 --port 8000
