"""Chat templates rendered as transformers does it. A module."""

import json

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment


class Gen(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser):
        ln = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_g"), [], [], body).set_lineno(ln)

    def _g(self, caller):
        return caller()


def template(src):
    def rex(m):
        raise jinja2.exceptions.TemplateError(m)

    e = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Gen, jinja2.ext.loopcontrols])
    e.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )
    e.globals["raise_exception"] = rex
    import datetime

    e.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)
    return e.from_string(src)
