import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, message: "" };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || "Unexpected rendering error" };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("UI ErrorBoundary caught:", error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="panel" style={{ margin: "1rem 0" }}>
          <h3>Workspace Render Error</h3>
          <p className="muted">{this.state.message}</p>
          <button className="btn" onClick={() => this.setState({ hasError: false, message: "" })}>
            Retry Workspace
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
