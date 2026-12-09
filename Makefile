PYTHONPATH := src
PYTHON := python3

.PHONY: test demo bench fault-replay serve

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m icestorage_chiller_inv.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m icestorage_chiller_inv.cli bench --items 400

fault-replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m icestorage_chiller_inv.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m icestorage_chiller_inv.cli serve --host 0.0.0.0 --port 8000
