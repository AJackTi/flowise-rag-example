# Hướng dẫn Hỗ trợ IT nội bộ — Skyline Tech

Tài liệu hướng dẫn xử lý sự cố máy tính, thiết lập MFA và quy trình mở yêu cầu IT Helpdesk tại Skyline Tech.

## Mở yêu cầu hỗ trợ (`IT-HELPDESK`)
- Mọi yêu cầu cấp quyền truy cập, thay thế thiết bị hoặc lỗi phần mềm gửi qua kênh Slack `#it-helpdesk` hoặc cổng `helpdesk.skylinetech.example`.
- Cam kết phản hồi (SLA) cho sự cố khóa tài khoản / mất laptop là **30 phút**; yêu cầu cấp phần mềm thông thường là **1 ngày làm việc**.

## Bảo mật thiết bị và xác thực đa yếu tố (MFA)
- Mọi laptop công ty bắt buộc bật mã hóa ổ đĩa toàn phần (**FileVault** trên macOS / **BitLocker** trên Windows) và tự động khóa màn hình sau **5 phút**.
- Bắt buộc dùng khóa phần cứng **YubiKey** hoặc ứng dụng TOTP cho tài khoản SSO, GitHub và hạ tầng Cloud.
