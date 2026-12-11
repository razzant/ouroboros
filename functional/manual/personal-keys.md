# Ручная проверка: первое согласие и личные ключи

Проверка проходит в обычном интерфейсе: первое согласие владельца, add A, add B, revoke A. Её ведёт человек. CI её не запускает, и вердикт workflow её не учитывает. Надписи интерфейса приведены по рабочему дереву продукта на 10.12.2026; при сверке с закреплённым коммитом нужно проверить, что они не изменились.

## Что нужно заранее

- **Windows**, одноразовая тестовая машина. Ouroboros установлен из проверяемой сборки. Пользователь вошёл под **обычной (не администраторской) учёткой**: ключом доступа (passkey) подтверждаются только ключи в собственном файле этой учётки. Рядом администратор, который введёт свои данные в окне Windows при Setup. Страница Ouroboros открывается со второго устройства по https-адресу с именем хоста; адрес по IP или по plain HTTP не подходит.
- **Второе устройство, например телефон.** Нужен браузер с поддержкой passkey. Все действия D2–D5 в интерфейсе выполняйте в этом браузере по одному и тому же HTTPS-адресу. Python или SSH на телефоне не нужны.
- **Клиент для проверки входа.** Команды `keycheck.py` выполните на тестовом ноутбуке с OpenSSH (`ssh`, `ssh-keygen`, `ssh-keyscan`), Python 3.9+ и копией папки `functional/`. Это может быть второе устройство, если на нём есть всё перечисленное. Закрытые ключи A и B остаются на ноутбуке; в браузер для вставки передаются только строки из файлов `A.pub` и `B.pub`.
- Все файлы проверки лежат в одной новой папке, ниже `/tmp/qual-keys`. Ключи создаются на один раз, данные синтетические, личные ключи не используются.

`USER@HOST` — SSH-имя, которое показывает Settings → Host computer.

## На самой Windows (очно)

**W1. Исходный снимок, до любых изменений, в том числе до Setup.** В обычном окне PowerShell под этой же учёткой вставьте блок ниже целиком, от `& {` до последней `}`, и нажмите Enter. Он только читает файл ключей учётки и печатает одну строку: число строк и контрольную сумму по строкам, например `0:e3b0c44298fc1c14`, если файла нет или он пуст. Сами ключи он не показывает. Запишите эту строку.

```powershell
& {
  $ErrorActionPreference = 'Stop'
  try {
    $f = "$env:USERPROFILE\.ssh\authorized_keys"
    try { $raw = [IO.File]::ReadAllLines($f) }
    catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] { $raw = @() }
    $sha = [Security.Cryptography.SHA256]::Create()
    $hex = { param([byte[]]$b) -join ($sha.ComputeHash($b) | ForEach-Object { $_.ToString('x2') }) }
    $h = @($raw | ForEach-Object { $_.Trim([char[]]" `t") } | Where-Object { $_ } |
           ForEach-Object { & $hex ([Text.Encoding]::UTF8.GetBytes($_)) })
    "$($h.Count):" + (& $hex ([Text.Encoding]::ASCII.GetBytes($h -join "`n"))).Substring(0, 16)
  } catch {
    Write-Host "W1 STOP: no snapshot of the key file. Do not run Setup. $($_.Exception.Message)" -ForegroundColor Red
  }
}
```

**Если напечатано `W1 STOP`, любая другая ошибка или вообще не строка вида `число:16 знаков`, проверка на этом останавливается: Setup и все следующие шаги не выполняйте.** Без исходного снимка нельзя показать, что прежние ключи сохранились. Отсутствующим файл считается, только когда Windows отвечает, что файла или папки нет; отказ в доступе, занятый файл и любая другая ошибка чтения дают `W1 STOP`.

**W2. Setup.** Только после того как W1 напечатал свою строку. В приложении Ouroboros: Settings → Host computer → включите **Accept connections from my other computers** и нажмите **Set up…**. Откроется окно «Set up connections to this computer»; поле **Key from your other computer (optional)** оставьте пустым и нажмите **Set up**. Подтвердите в окне приложения, затем администратор подтверждает запрос Windows («Windows PowerShell»). Ожидается «Done. Windows applied every step.» или «Nothing to change…».

**W3. Отпечаток хоста.** На карточке Host computer есть строка «At the first connection, check that the key fingerprint it shows is …». Запишите отпечаток `SHA256:…`.

**W4. Первый passkey.** Когда браузер второго устройства покажет match code (шаг D2), здесь же: Host computer → Approval from another device → **Review and add**, сверьте match code и подтвердите в окне приложения. Ожидается «Passkey added.»

## На втором устройстве

**D1. Ключи и хост, до любого входа.**

```
python3 manual/keycheck.py new  /tmp/qual-keys/run1
python3 manual/keycheck.py host /tmp/qual-keys/run1 USER@HOST SHA256:<отпечаток из W3>
```

`new` создаёт два новых ключа A и B и откажется писать в существующую папку. `host` читает ключ хоста через `ssh-keyscan` и сохраняет его, только если отпечаток совпал с W3. Иначе печатает `FAIL` и ничего не сохраняет. Все дальнейшие входы проверяют этот ключ строго, и без шага `host` команды не запускаются.

**D2. Passkey.** Откройте https-адрес этого ПК → Settings → Host computer → Approval from another device → **Add a passkey on this device**. Браузер покажет match code; подтвердите его на Windows (W4).

**D3. Add A.** В браузере: Host computer → **Set up…** → в открывшемся поле **Key from your other computer (optional)** вставьте строку ключа A → **Set up** → «Approve this change?» → **Approve with passkey**. Затем:

```
python3 manual/keycheck.py added /tmp/qual-keys/run1 A USER@HOST --before <результат W1>
```

Ожидается `login A: ok` и `PASS`: к исходной последовательности непустых строк добавилась одна строка A, а B ещё нет. Проверка учитывает порядок и дубликаты. Она не различает изменения в пустых строках, пробелах и табуляции по краям строки и окончаниях строк; сохранность исходных байтов отдельно проверяет тест записи в файл.

**D4. Add B.** Тем же путём добавьте ключ B, затем `python3 manual/keycheck.py added /tmp/qual-keys/run1 B USER@HOST`. Ожидается `login A: ok`, `login B: ok` и `PASS`: в файле ровно на одну строку больше (B), остальные строки на месте.

**D5. Revoke A.** В браузере: **Keys Ouroboros added for your account** → у ключа A **Remove** → **Approve with passkey**. Ожидается «Removed the line Ouroboros added for key …». Предупреждение «The file still has N other line(s) with the same key, as it was.» появляется, только если в файле осталась ещё одна строка того же ключа A, а не из-за ключа B или других ключей. Здесь его быть не должно. Затем:

```
python3 manual/keycheck.py final /tmp/qual-keys/run1 USER@HOST
```

Ожидается в одном раунде `login A: auth_denied`, `login B: ok` и `PASS`: файл совпадает с исходным из W1 плюс одна строка B, и ни одной строки A.

**D6. Уборка** (по желанию). Удалите ключ B так же, как A. Удалите passkey (Approval from another device → **Remove** или **Turn off approval from other devices**) и папку `/tmp/qual-keys/run1`.

## Как читать итог

- `PASS` засчитывается, только если сервер SSH ответил по существу: `ok` (ключ принят) или `auth_denied` (ключ отклонён сервером).
- `timeout`, `network`, `host_key` и `other` дают `NOT-PROVEN`: такой отказ не доказывает отзыв. Повторите шаг, когда сеть заработает.
- `FAIL` означает противоположный ответ (например, отозванный A всё ещё входит), несовпадение ключа хоста или изменение прежних строк файла.
- Файл ключей читается по SSH ключом, который работает в этот момент. В папке проверки остаются только хеши строк и сводка W1, текст файла нигде не печатается и не сохраняется.
