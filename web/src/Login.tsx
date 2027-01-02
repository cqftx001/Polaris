import { useState } from "react";
import { Api, ApiError, explain } from "./api";

interface Props {
  expired: boolean;
  onToken: (token: string, remember: boolean) => void;
}

export function Login({ expired, onToken }: Props) {
  const [token, setToken] = useState("");
  const [remember, setRemember] = useState(false);
  const [checking, setChecking] = useState(false);
  const [problem, setProblem] = useState(expired ? "访问令牌已经失效，请重新填写。" : null);

  const check = async () => {
    const value = token.trim();
    // Nothing else fits into a header, and fetch would report it like a broken network.
    if (!/^[\x21-\x7e]+$/.test(value)) {
      setProblem("令牌只能有英文字母、数字和符号，中间没有空格。");
      return;
    }
    setChecking(true);
    setProblem(null);
    try {
      await new Api(value).sessions(1);
      onToken(value, remember);
    } catch (error) {
      setChecking(false);
      const refused = error instanceof ApiError && error.status === 401;
      setProblem(refused ? "这个令牌不对。" : explain(error));
    }
  };

  return (
    <main className="login">
      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (!checking) void check();
        }}
      >
        <h1>Polaris</h1>
        <label>
          访问令牌
          <input
            type="password"
            value={token}
            autoComplete="off"
            spellCheck={false}
            autoFocus
            onChange={(event) => setToken(event.target.value)}
          />
        </label>
        <p className="hint">就是 .env 里 POLARIS_API_TOKENS 中冒号后面的那一段。</p>
        <label className="check">
          <input
            type="checkbox"
            checked={remember}
            onChange={(event) => setRemember(event.target.checked)}
          />
          在这台电脑上记住
        </label>
        {problem && (
          <p className="warning" role="alert">
            {problem}
          </p>
        )}
        <button type="submit" className="primary" disabled={checking || !token.trim()}>
          {checking ? "正在验证…" : "进入"}
        </button>
      </form>
    </main>
  );
}
