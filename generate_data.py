import pandas as pd
import os

# Danh sách 34 Tỉnh/Thành phố mới sau sáp nhập kèm các địa điểm du lịch tiêu biểu & từ khóa ảnh Wikimedia chuẩn xác
PROVINCES_34_DATA = [
    # I. Vùng trung du và miền núi phía Bắc (09 tỉnh)
    ("Tuyên Quang", "Khu di tích Tân Trào", "Di tích, Lịch sử", "Thủ đô khu giải phóng với cây đa Tân Trào, đình Hồng Thái và lán Nà Nưa gắn liền lịch sử dân tộc.", "Không gian lịch sử thiêng liêng giữa núi rừng|Nhiều cây xanh mát mẻ", 21.7789, 105.4519, "Tân Trào"),
    ("Tuyên Quang", "Đèo Mã Pí Lèng - Hà Giang", "Thiên nhiên, Khám phá", "Một trong tứ đại đỉnh đèo hùng vĩ nhất Việt Nam nhìn xuống dòng sông Nho Quế xanh ngọc bích.", "Cảnh quan núi non hùng vĩ choáng ngợp|Đi thuyền trên sông Nho Quế tuyệt vời", 23.2458, 105.4114, "Mã Pí Lèng"),
    ("Cao Bằng", "Thác Bản Giốc", "Thiên nhiên, Cảnh quan", "Thác nước tự nhiên lớn nhất Đông Nam Á với những tầng nước trắng xóa đổ xuống giữa núi rừng biên giới.", "Thác nước hùng vĩ đẹp như tranh vẽ|Không khí mát mẻ trong lành quanh năm", 22.8553, 106.7225, "Thác Bản Giốc"),
    ("Lai Châu", "Đèo Ô Quy Hồ", "Thiên nhiên, Check-in", "Cung đường đèo huyền thoại nối liền Lai Châu và Lào Cai, nổi tiếng với cổng trời và cảnh săn mây hoàng hôn.", "Hoàng hôn trên đèo đẹp xuất sắc|Khí hậu mát lạnh quanh năm", 22.3536, 103.7711, "Đèo Ô Quy Hồ"),
    ("Lào Cai", "Đỉnh Fansipan - Sa Pa", "Thiên nhiên, Khám phá", "Nóc nhà Đông Dương quanh năm mây phủ với tuyến cáp treo hiện đại và quần thể tâm linh trên đỉnh núi.", "Săn mây buổi sáng đẹp như chốn bồng lai|Cảnh quan từ cáp treo cực kỳ ấn tượng", 22.3033, 103.7750, "Fansipan"),
    ("Lào Cai", "Ruộng bậc thang Mù Cang Chải", "Thiên nhiên, Cảnh quan", "Danh thắng quốc gia đặc biệt với những thửa ruộng bậc thang vàng óng uốn lượn quanh sườn núi mùa lúa chín.", "Mùa lúa chín vàng rực đẹp ngỡ ngàng|Cảnh sắc thiên nhiên và con người thân thiện", 21.8492, 104.0867, "Mù Cang Chải"),
    ("Thái Nguyên", "Hồ Núi Cốc", "Thiên nhiên, Giải trí", "Khu du lịch sinh thái gắn liền với truyền thuyết nàng Công chàng Cốc với mặt hồ rộng lớn và nhiều đảo nhỏ.", "Mặt hồ rộng thoáng mát mẻ|Thích hợp đi dã ngoại cùng gia đình", 21.5786, 105.7069, "Hồ Núi Cốc"),
    ("Thái Nguyên", "Hồ Ba Bể", "Thiên nhiên, Nghỉ dưỡng", "Hồ nước ngọt tự nhiên trên núi lớn nhất Việt Nam được bao bọc bởi rừng nguyên sinh và hang động.", "Ngồi thuyền độc mộc trên hồ rất yên bình|Hệ sinh thái rừng núi hoang sơ", 22.4167, 105.6167, "Hồ Ba Bể"),
    ("Điện Biên", "Đồi A1 - Chiến trường Điện Biên Phủ", "Di tích, Lịch sử", "Quần thể di tích chiến trường Điện Biên Phủ lừng lẫy năm châu lưu giữ nhiều hiện vật lịch sử hào hùng.", "Tìm hiểu lịch sử vô cùng xúc động và tự hào|Khuôn viên được bảo tồn tốt", 21.3853, 103.0219, "Đồi A1"),
    ("Lạng Sơn", "Đỉnh Mẫu Sơn", "Thiên nhiên, Khám phá", "Vùng núi cao quanh năm sương mù bao phủ, nổi tiếng với kiến trúc biệt thự cổ và mùa đông có băng tuyết.", "Khí hậu lạnh độc đáo như châu Âu|Cảnh núi non hùng vĩ", 21.8436, 106.9606, "Mẫu Sơn"),
    ("Sơn La", "Đồi chè Trái Tim Mộc Châu", "Thiên nhiên, Check-in", "Những luống chè xanh mướt uốn lượn tạo hình trái tim giữa cao nguyên Mộc Châu trong lành.", "Không khí cao nguyên trong lành mùi lá chè|Chụp ảnh check-in cực kỳ thơ mộng", 20.8489, 104.7381, "Mộc Châu"),
    ("Phú Thọ", "Khu di tích Đền Hùng", "Di tích, Tâm linh", "Quần thể đền thờ các Vua Hùng trên núi Nghĩa Lĩnh linh thiêng, nơi cội nguồn của dân tộc Việt Nam.", "Không khí trang nghiêm linh thiêng|Rừng quốc gia xung quanh xanh mát", 21.3686, 105.3236, "Đền Hùng"),
    ("Phú Thọ", "Khu du lịch Tam Đảo", "Nghỉ dưỡng, Cà phê", "Thị trấn mờ sương trên núi với khí hậu mát mẻ quanh năm, nhà thờ đá cổ và nhiều quán cà phê săn mây.", "Khí hậu mát lạnh quanh năm|Nhiều quán cà phê view thung lũng cực chill", 21.4567, 105.6436, "Tam Đảo"),
    ("Phú Thọ", "Bản Lác - Mai Châu", "Văn hóa, Nghỉ dưỡng", "Thung lũng bình yên với những nếp nhà sàn truyền thống của người Thái, cánh đồng lúa xanh và ẩm thực núi rừng.", "Không gian bình yên thích hợp nghỉ dưỡng cuối tuần|Đồ ăn dân tộc ngon và người dân mến khách", 20.6542, 105.0681, "Mai Châu"),

    # II. Vùng đồng bằng sông Hồng (06 tỉnh, thành)
    ("TP. Hà Nội", "Hồ Hoàn Kiếm", "Di tích, Cảnh quan", "Trái tim thủ đô với tháp Rùa cổ kính, cầu Thê Húc đỏ rực và không gian phố đi bộ nhộn nhịp.", "Không khí trong lành buổi sáng|Cảnh đẹp cổ kính mang đậm nét văn hóa Hà Nội", 21.0285, 105.8542, "Hồ Hoàn Kiếm"),
    ("TP. Hà Nội", "Văn Miếu - Quốc Tử Giám", "Di tích, Văn hóa", "Quần thể kiến trúc cổ kính, trường đại học đầu tiên của Việt Nam với nhiều cây xanh cổ thụ.", "Kiến trúc cổ rất đẹp và trang nghiêm|Nơi tuyệt vời để tìm hiểu lịch sử", 21.0293, 105.8355, "Văn Miếu - Quốc Tử Giám"),
    ("TP. Hải Phòng", "Đảo Cát Bà & Vịnh Lan Hạ", "Biển đảo, Nghỉ dưỡng", "Quần đảo ngọc miền Bắc với những bãi tắm trong xanh, vịnh Lan Hạ hoang sơ và vườn quốc gia đa dạng sinh học.", "Vịnh Lan Hạ đẹp và yên tĩnh hơn Hạ Long|Hải sản tươi ngon giá phải chăng", 20.7275, 107.0481, "Quần đảo Cát Bà"),
    ("TP. Hải Phòng", "Khu di tích Côn Sơn - Kiếp Bạc", "Di tích, Lịch sử", "Quần thể di tích gắn liền với danh nhân Nguyễn Trãi và Hưng Đạo Đại Vương Trần Quốc Tuấn giữa rừng thông xanh.", "Rừng thông xanh mát không khí thanh bình|Di tích lịch sử được chăm sóc rất sạch đẹp", 21.1489, 106.3861, "Côn Sơn - Kiếp Bạc"),
    ("Bắc Ninh", "Chùa Dâu & Làng tranh Đông Hồ", "Văn hóa, Di tích", "Vùng đất Kinh Bắc đậm đà bản sắc quan họ với ngôi chùa cổ nhất Việt Nam và nghề làm tranh dân gian.", "Giá trị văn hóa lịch sử sâu sắc|Trải nghiệm tự tay in tranh Đông Hồ rất thú vị", 21.0339, 106.0383, "Chùa Dâu"),
    ("Bắc Ninh", "Chùa Vĩnh Nghiêm", "Tâm linh, Văn hóa", "Ngôi cổ tự nổi tiếng với kho mộc bản kinh Phật được UNESCO công nhận là Di sản tư liệu thế giới.", "Kiến trúc chùa cổ kính thanh tịnh|Không gian rộng rãi nhiều cây xanh", 21.2133, 106.3264, "Chùa Vĩnh Nghiêm"),
    ("Quảng Ninh", "Vịnh Hạ Long", "Thiên nhiên, Biển đảo", "Di sản thiên nhiên thế giới với hàng nghìn đảo đá vôi kỳ vĩ trên làn nước xanh ngọc bích và các hang động tráng lệ.", "Kỳ quan thiên nhiên quá hùng vĩ|Trải nghiệm ngủ du thuyền và chèo kayak rất đáng tiền", 20.9101, 107.1839, "Vịnh Hạ Long"),
    ("Quảng Ninh", "Khu di tích Yên Tử", "Tâm linh, Khám phá", "Đất tổ Phật giáo Trúc Lâm với chùa Đồng trên đỉnh núi thiêng và hệ thống rừng tùng cổ thụ hàng trăm năm tuổi.", "Không gian tâm linh thanh tịnh giữa mây ngàn|Đi cáp treo ngắm rừng trúc rất đẹp", 21.1583, 106.7186, "Núi Yên Tử"),
    ("Hưng Yên", "Phố Hiến", "Văn hóa, Check-in", "Thương cảng sầm uất xưa kia với những công trình kiến trúc cổ kính, chùa Chuông và văn miếu Xích Đằng.", "Không gian yên bình cổ kính|Nhiều di tích kiến trúc đẹp", 20.6464, 106.0511, "Phố Hiến"),
    ("Hưng Yên", "Chùa Keo Thái Bình", "Tâm linh, Di tích", "Ngôi chùa gỗ cổ kính gần 400 năm tuổi với nghệ thuật chạm khắc gỗ tinh xảo bậc nhất Việt Nam.", "Kiến trúc gỗ cổ truyền độc đáo|Không gian thanh tịnh trang nghiêm", 20.3636, 106.2961, "Chùa Keo"),
    ("Ninh Bình", "Quần thể Danh thắng Tràng An", "Thiên nhiên, Di tích", "Di sản hỗn hợp thế giới với hệ thống hang động xuyên thủy kỳ ảo và núi đá vôi trùng điệp soi bóng nước.", "Ngồi thuyền ngắm cảnh núi non cực kỳ thư giãn|Cảnh đẹp tựa chốn tiên cảnh", 20.2506, 105.9375, "Quần thể danh thắng Tràng An"),
    ("Ninh Bình", "Chùa Tam Chúc", "Tâm linh, Cảnh quan", "Quần thể du lịch tâm linh lớn bậc nhất thế giới tựa lưng vào núi Thất Tinh và hướng mặt ra hồ Lục Nhạc mênh mông.", "Quy mô hoành tráng kiến trúc tinh xảo|Cảnh sơn thủy hữu tình rất thanh tịnh", 20.5758, 105.8058, "Chùa Tam Chúc"),

    # III. Vùng Bắc Trung Bộ (05 tỉnh, thành)
    ("Thanh Hóa", "Khu bảo tồn thiên nhiên Pù Luông", "Thiên nhiên, Nghỉ dưỡng", "Thung lũng xanh mướt với ruộng bậc thang, guồng nước tre và các khu nghỉ dưỡng sinh thái ẩn mình trong mây.", "Không gian xanh yên tĩnh tuyệt đối|Thức dậy giữa biển mây và ruộng bậc thang rất thích", 20.4533, 105.2167, "Pù Luông"),
    ("Thanh Hóa", "Thành nhà Hồ", "Di tích, Lịch sử", "Di sản văn hóa thế giới với kiến trúc thành đá độc đáo bậc nhất Đông Nam Á được xây dựng từ thế kỷ 14.", "Kiến trúc đá kỳ vĩ trường tồn với thời gian|Giá trị lịch sử đặc sắc", 20.0778, 105.6047, "Thành nhà Hồ"),
    ("Nghệ An", "Khu di tích Kim Liên - Nam Đàn", "Di tích, Lịch sử", "Quê hương Chủ tịch Hồ Chí Minh với làng Sen, làng Hoàng Trù mộc mạc, lũy tre xanh và ao sen thơm ngát.", "Không gian mộc mạc giản dị đầy xúc động|Cảnh làng quê Việt Nam thanh bình", 18.6733, 105.5567, "Khu di tích Kim Liên"),
    ("Hà Tĩnh", "Biển Thiên Cầm", "Biển đảo, Nghỉ dưỡng", "Bãi biển hình cánh cung hoang sơ với bờ cát trắng mịn, nước biển trong vắt và hải sản tươi ngon.", "Biển sạch sóng êm rất thích hợp tắm biển|Không quá đông đúc xô bồ", 18.2583, 106.1139, "Thiên Cầm"),
    ("Quảng Trị", "Động Phong Nha - Kẻ Bàng", "Thiên nhiên, Khám phá", "Vương quốc hang động kỳ vĩ với hệ thống thạch nhũ tráng lệ, sông ngầm xanh ngắt và rừng nguyên sinh.", "Hang động kỳ vĩ bậc nhất thế giới|Thiên nhiên hoang sơ tráng lệ", 17.5908, 106.2833, "Vườn quốc gia Phong Nha - Kẻ Bàng"),
    ("Quảng Trị", "Thành cổ Quảng Trị", "Di tích, Lịch sử", "Di tích quốc gia đặc biệt ghi dấu 81 ngày đêm lịch sử hào hùng, là điểm đến tri ân thiêng liêng bên dòng Thạch Hãn.", "Không gian trang nghiêm đầy xúc động|Ý nghĩa lịch sử sâu sắc", 16.7536, 107.1853, "Thành cổ Quảng Trị"),
    ("TP. Huế", "Đại Nội Huế", "Di tích, Lịch sử", "Quần thể cung điện hoàng gia triều Nguyễn với kiến trúc cung đình uy nghiêm, tường thành cổ kính rêu phong.", "Kiến trúc cung đình cổ kính uy nghiêm|Mang đậm dấu ấn lịch sử cố đô", 16.4698, 107.5784, "Hoàng thành Huế"),
    ("TP. Huế", "Chùa Thiên Mụ", "Tâm linh, Cảnh quan", "Ngôi chùa cổ linh thiêng trên đồi Hà Khê soi bóng xuống dòng sông Hương thơ mộng với tháp Phước Duyên 7 tầng.", "Ngắm hoàng hôn từ cổng chùa xuống sông rất lãng mạn|Không gian thanh tịnh yên bình", 16.4533, 107.5448, "Chùa Thiên Mụ"),

    # IV. Vùng duyên hải Nam Trung Bộ và Tây Nguyên (06 tỉnh, thành)
    ("TP. Đà Nẵng", "Bà Nà Hills - Cầu Vàng", "Giải trí, Check-in", "Khu nghỉ dưỡng trên đỉnh núi Chúa nổi tiếng với Cầu Vàng được nâng đỡ bởi đôi bàn tay khổng lồ và làng Pháp cổ kính.", "Cầu Vàng kiến trúc độc đáo chụp hình siêu đẹp|Khí hậu trên núi mát mẻ dễ chịu", 15.9977, 107.9881, "Cầu Vàng"),
    ("TP. Đà Nẵng", "Phố cổ Hội An", "Văn hóa, Check-in", "Đô thị cổ trầm mặc với những ngôi nhà tường vàng, giàn hoa giấy và hàng nghìn đèn lồng lung linh bên sông Hoài.", "Buổi tối đèn lồng lung linh huyền ảo|Nhiều quán cà phê sân thượng ngắm mái ngói cực chill", 15.8801, 108.3380, "Phố cổ Hội An"),
    ("Quảng Ngãi", "Đảo Lý Sơn", "Biển đảo, Khám phá", "Vương quốc tỏi giữa biển khơi với cổng Tò Vò đá núi lửa độc đáo, đỉnh Thới Lới và làn nước biển trong vắt.", "Cảnh biển đảo hoang sơ hùng vĩ|Nước biển trong nhìn thấy đáy", 15.3814, 109.1178, "Lý Sơn"),
    ("Quảng Ngãi", "Khu du lịch sinh thái Măng Đen", "Thiên nhiên, Nghỉ dưỡng", "Được mệnh danh là Đà Lạt thứ hai với rừng thông nguyên sinh bạt ngàn, thác Pa Sỹ và khí hậu se lạnh quanh năm.", "Rừng thông hoang sơ yên tĩnh cực kỳ thư giãn|Khí hậu mát lạnh dễ chịu", 14.5958, 108.2936, "Măng Đen"),
    ("Gia Lai", "Biển Hồ T'Nưng Pleiku", "Thiên nhiên, Cảnh quan", "Đôi mắt Pleiku với mặt hồ nước ngọt rộng lớn nằm trên miệng núi lửa đã tắt, bao quanh là rừng thông xanh ngắt.", "Mặt hồ xanh biếc gió mát lồng lộng|Không gian thơ mộng yên bình", 14.0489, 108.0014, "Biển Hồ"),
    ("Gia Lai", "Kỳ Co - Eo Gió Quy Nhơn", "Biển đảo, Check-in", "Tuyệt tác thiên nhiên với eo biển núi đá uốn lượn ôm trọn làn nước xanh hai màu và bãi cát vàng óng ả.", "Nước biển xanh ngọc bích cực kỳ đẹp|Con đường đi bộ ven vách núi Eo Gió chụp hình xuất sắc", 13.8617, 109.2933, "Quy Nhơn"),
    ("Đắk Lắk", "Bảo tàng Thế giới Cà phê", "Văn hóa, Cà phê", "Công trình kiến trúc lấy cảm hứng từ nhà dài Tây Nguyên độc đáo, nơi lưu giữ hàng nghìn hiện vật văn hóa cà phê.", "Kiến trúc cực kỳ ấn tượng chụp ảnh góc nào cũng đẹp|Thưởng thức cà phê Buôn Ma Thuột chuẩn vị", 12.6908, 108.0592, "Buôn Ma Thuột"),
    ("Đắk Lắk", "Gành Đá Đĩa", "Thiên nhiên, Check-in", "Kỳ quan địa chất độc đáo với hàng nghìn cột đá bazan hình lăng trụ xếp chồng lên nhau ngay sát bờ biển.", "Kỳ quan đá tự nhiên có một không hai|Sóng biển vỗ vào ghềnh đá tạo khung cảnh rất hùng vĩ", 13.3536, 109.2939, "Gành Đá Đĩa"),
    ("Khánh Hoà", "Tháp Bà Ponagar Nha Trang", "Di tích, Văn hóa", "Quần thể kiến trúc đền tháp Chăm Pa cổ kính nằm trên đồi Cù Lao nhìn xuống cửa sông Cái và biển Nha Trang.", "Kiến trúc Chăm Pa cổ kính tinh xảo|Từ trên đồi nhìn xuống biển rất đẹp", 12.2654, 109.1955, "Tháp Bà Ponagar"),
    ("Khánh Hoà", "Vịnh Vĩnh Hy & Hang Rái", "Biển đảo, Thiên nhiên", "Một trong những vịnh biển đẹp và hoang sơ nhất Việt Nam với rạn san hô cổ hóa thạch độc đáo tại Hang Rái.", "Cảnh sắc hoang sơ bình yên|Đón bình minh ở Hang Rái đẹp tuyệt vời", 11.7208, 109.1969, "Vịnh Vĩnh Hy"),
    ("Lâm Đồng", "Hồ Tuyền Lâm Đà Lạt", "Thiên nhiên, Nghỉ dưỡng", "Hồ nước ngọt rộng lớn bao quanh bởi rừng thông xanh bạt ngàn, thích hợp chèo SUP và uống cà phê ngắm hoàng hôn.", "Không gian yên tĩnh rừng thông bao quanh|Chèo thuyền SUP ngắm hoàng hôn rất lãng mạn", 11.9036, 108.4357, "Hồ Tuyền Lâm"),
    ("Lâm Đồng", "Mũi Né - Đồi Cát Bay", "Thiên nhiên, Khám phá", "Tiểu sa mạc cát vàng mênh mông nổi tiếng với hoạt động trượt cát, xe địa hình và ngắm bình minh trên biển.", "Trải nghiệm chạy xe jeep và trượt cát cực vui|Ngắm bình minh trên đồi cát đẹp tuyệt vời", 10.9506, 108.2858, "Mũi Né"),
    ("Lâm Đồng", "Hồ Tà Đùng", "Thiên nhiên, Cảnh quan", "Vịnh Hạ Long trên cao nguyên với hàng chục hòn đảo lớn nhỏ nhô lên giữa mặt hồ thủy điện xanh ngắt.", "Cảnh quan núi non sông nước hùng vĩ|Cắm trại ngắm hoàng hôn trên hồ rất tuyệt", 11.8953, 107.9886, "Hồ Tà Đùng"),

    # V. Vùng Đông Nam Bộ (03 tỉnh, thành)
    ("TP. Đồng Nai", "Vườn quốc gia Cát Tiên", "Thiên nhiên, Khám phá", "Khu dự trữ sinh quyển thế giới với những cây tung cổ thụ hàng trăm năm tuổi, Bàu Sấu và tour xem thú đêm.", "Trải nghiệm đạp xe xuyên rừng cực kỳ thích|Gần Sài Gòn mà thiên nhiên rất hoang sơ", 11.4231, 107.4286, "Vườn quốc gia Cát Tiên"),
    ("TP. Đồng Nai", "Vườn quốc gia Bù Gia Mập", "Thiên nhiên, Khám phá", "Khu rừng nguyên sinh chuyển tiếp từ Tây Nguyên xuống đồng bằng Nam Bộ với hệ động thực vật phong phú và thác nước đẹp.", "Trekking xuyên rừng và tắm suối rất thú vị|Không khí rừng nguyên sinh trong lành", 12.1967, 107.2036, "Vườn quốc gia Bù Gia Mập"),
    ("Tây Ninh", "Núi Bà Đen", "Tâm linh, Khám phá", "Nóc nhà Nam Bộ với hệ thống cáp treo hiện đại, tượng Phật Bà Tây Bổ Đà Sơn bằng đồng cao nhất châu Á.", "Cảnh quan trên đỉnh núi hùng vĩ mát mẻ|Đi cáp treo ngắm cảnh đồng bằng từ trên cao", 11.3736, 106.1742, "Núi Bà Đen"),
    ("Tây Ninh", "Làng nổi Tân Lập", "Thiên nhiên, Check-in", "Khu du lịch sinh thái rừng tràm ngập nước với con đường xi măng xuyên rừng tràm dài 5km cực kỳ thơ mộng.", "Đi bộ dưới tán rừng tràm xanh mướt rất mát|Chụp ảnh check-in phong cách thiên nhiên", 10.6789, 105.9436, "Làng nổi Tân Lập"),
    ("TP. Hồ Chí Minh", "Dinh Độc Lập", "Di tích, Lịch sử", "Công trình kiến trúc lịch sử nổi tiếng giữa trung tâm Sài Gòn với khuôn viên nhiều cây xanh cổ thụ.", "Kiến trúc độc đáo khuôn viên xanh mát giữa thành phố|Lưu giữ nhiều hiện vật lịch sử quý giá", 10.7769, 106.6953, "Dinh Độc Lập"),
    ("TP. Hồ Chí Minh", "Tượng Chúa Kitô Vua Vũng Tàu", "Tâm linh, Cảnh quan", "Biểu tượng của thành phố biển Vũng Tàu nằm trên đỉnh núi Nhỏ, nơi ngắm toàn cảnh biển Bãi Sau tuyệt đẹp.", "Leo lên tay Chúa ngắm toàn cảnh biển Vũng Tàu cực đẹp|Gió biển mát rượi", 10.3264, 107.0844, "Tượng Chúa Kitô Vua (Vũng Tàu)"),
    ("TP. Hồ Chí Minh", "Khu du lịch Đại Nam", "Giải trí, Văn hóa", "Quần thể du lịch quy mô lớn với đền thờ Đại Nam Quốc Tự uy nghiêm, vườn thú mở và biển nhân tạo.", "Khuôn viên rộng lớn nhiều trò chơi giải trí|Kiến trúc đền thờ hoành tráng", 11.0436, 106.6264, "Khu du lịch Đại Nam"),

    # VI. Vùng đồng bằng sông Cửu Long (05 tỉnh, thành)
    ("Đồng Tháp", "Làng hoa Sa Đéc", "Check-in, Văn hóa", "Thủ phủ hoa kiểng lớn nhất miền Tây rực rỡ sắc màu quanh năm với những giàn hoa trồng trên mặt nước độc đáo.", "Hàng nghìn loài hoa khoe sắc rực rỡ|Chụp ảnh áo dài ở làng hoa đẹp xuất sắc", 10.3136, 105.7436, "Sa Đéc"),
    ("Đồng Tháp", "Cù lao Thới Sơn", "Văn hóa, Thiên nhiên", "Trải nghiệm du lịch miệt vườn sông nước với chèo xuồng ba lá dưới rặng dừa nước và nghe đờn ca tài tử.", "Chèo xuồng ba lá trong rạch dừa nước rất thú vị|Trái cây miệt vườn tươi ngon", 10.3436, 106.3619, "Cù lao Thới Sơn"),
    ("An Giang", "Rừng tràm Trà Sư", "Thiên nhiên, Cảnh quan", "Khu rừng ngập nước tiêu biểu của vùng Tây sông Hậu với thảm bèo xanh mướt phủ kín mặt nước và hàng nghìn loài chim cò.", "Ngồi tắc ráng lướt trên thảm bèo xanh đẹp như cổ tích|Hệ sinh thái chim cò phong phú", 10.5736, 105.0836, "Rừng tràm Trà Sư"),
    ("An Giang", "Bãi Sao Phú Quốc", "Biển đảo, Nghỉ dưỡng", "Bãi biển đẹp bậc nhất đảo ngọc với bờ cát trắng mịn như kem, nước biển xanh ngọc bích êm ả và hàng dừa nghiêng bóng.", "Cát trắng mịn như kem nước biển trong vắt|Thích hợp nghỉ dưỡng tắm biển", 10.0569, 104.0353, "Phú Quốc"),
    ("Vĩnh Long", "Ao Bà Om & Chùa Âng", "Văn hóa, Di tích", "Danh thắng nổi tiếng của đồng bào Khmer với mặt hồ phẳng lặng được bao quanh bởi hàng trăm cây dầu cổ thụ rễ nổi độc đáo.", "Những gốc cây cổ thụ rễ nổi kỳ lạ và rất đẹp|Không gian văn hóa Khmer đặc sắc", 9.9189, 106.3236, "Ao Bà Om"),
    ("Vĩnh Long", "Khu du lịch Cồn Phụng", "Văn hóa, Giải trí", "Xứ dừa xanh mát với các xưởng làm kẹo dừa thủ công, đi xe ngựa đường làng và trò chơi dân gian sông nước.", "Nhiều trò chơi sông nước vui nhộn|Người dân miền Tây hiếu khách thân thiện", 10.3364, 106.3736, "Cồn Phụng"),
    ("TP. Cần Thơ", "Chợ Nổi Cái Răng", "Văn hóa, Ẩm thực", "Nét văn hóa sông nước đặc trưng miền Tây với hàng trăm ghe thuyền mua bán nông sản và thưởng thức hủ tiếu trên sông.", "Trải nghiệm ăn sáng uống cà phê trên ghe rất thú vị|Nên đi từ sáng sớm để thấy chợ đông vui nhất", 10.0044, 105.7456, "Chợ nổi Cái Răng"),
    ("TP. Cần Thơ", "Bến Ninh Kiều", "Cảnh quan, Giải trí", "Biểu tượng du lịch Cần Thơ bên bờ sông Hậu thơ mộng với cầu đi bộ tình yêu lung linh ánh đèn và du thuyền nhà hàng.", "Buổi tối dạo mát bên bờ sông Hậu rất dễ chịu|Đi du thuyền nghe đờn ca tài tử rất đáng thử", 10.0342, 105.7885, "Bến Ninh Kiều"),
    ("Cà Mau", "Mũi Cà Mau", "Thiên nhiên, Check-in", "Điểm cực Nam thiêng liêng trên đất liền của Tổ quốc với biểu tượng con tàu hướng ra biển lớn và hệ sinh thái rừng ngập mặn.", "Cảm giác đặt chân đến điểm tận cùng phía Nam rất ý nghĩa|Rừng đước ngập mặn bạt ngàn", 8.6014, 104.7236, "Mũi Cà Mau"),
    ("Cà Mau", "Nhà Công tử Bạc Liêu", "Di tích, Văn hóa", "Ngôi biệt thự mang kiến trúc Pháp sang trọng bậc nhất Nam Kỳ lục tỉnh gắn liền với giai thoại về Công tử Bạc Liêu.", "Kiến trúc cổ điển sang trọng lưu giữ nhiều đồ cổ|Hướng dẫn viên kể chuyện giai thoại rất cuốn hút", 9.2889, 105.7236, "Nhà công tử Bạc Liêu")
]

os.makedirs("data", exist_ok=True)
rows = []
for idx, item in enumerate(PROVINCES_34_DATA, start=1):
    rows.append({
        "id": idx,
        "name": item[1],
        "city": item[0],
        "category": item[2],
        "description": item[3],
        "reviews": item[4],
        "lat": item[5],
        "lon": item[6],
        "wiki_query": item[7]
    })

df = pd.DataFrame(rows)
df.to_csv("data/places.csv", index=False, encoding="utf-8")
print(f"Đã tạo thành công {len(df)} địa điểm trải dài đúng {df['city'].nunique()} Tỉnh/Thành phố mới vào file data/places.csv!")