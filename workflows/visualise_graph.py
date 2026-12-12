from pathlib import Path

from workflows.graph import enterprise_graph


output_directory = Path("docs")

output_directory.mkdir(exist_ok=True)


graph = enterprise_graph.get_graph()

mermaid_code = graph.draw_mermaid()


path = output_directory / "langgraph_architecture.mmd"

path.write_text(
    mermaid_code,
    encoding="utf-8"
)

print(mermaid_code)

print("Diagram saved:", path)

try:

    png = graph.draw_mermaid_png()

    image_path = (

        output_directory

        / "langgraph_architecture.png"

    )

    image_path.write_bytes(png)

    print("PNG saved:", image_path)

except Exception as error:

    print("PNG generation unavailable:", error)