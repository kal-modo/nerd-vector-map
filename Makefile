PYTHON ?= python
MEDIUM ?= vn

.PHONY: ingest clean embed-text embed-tag-taste reduce-cluster evaluate export-web serve test all

ingest:
	$(PYTHON) -m src.ingest --medium $(MEDIUM)

clean:
	$(PYTHON) -m src.clean --medium $(MEDIUM)

embed-text:
	$(PYTHON) -m src.embed_text --medium $(MEDIUM)

embed-tag-taste:
	$(PYTHON) -m src.embed_tag_taste --medium $(MEDIUM)

reduce-cluster:
	$(PYTHON) -m src.reduce_cluster --medium $(MEDIUM)

evaluate:
	$(PYTHON) -m src.evaluate --medium $(MEDIUM)

export-web:
	$(PYTHON) -m src.export_web --medium $(MEDIUM)

serve:
	$(PYTHON) -m http.server 8000 -d web

test:
	$(PYTHON) -m pytest -s tests/

all: ingest clean embed-text embed-tag-taste reduce-cluster evaluate export-web
